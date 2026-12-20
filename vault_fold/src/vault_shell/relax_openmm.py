# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Relax one chain among its symmetry mates in OpenMM, restrained to its starting coordinates."""

import random

import numpy as np
import openmm
from openmm import app
from openmm.unit import angstrom, kilojoule_per_mole, nanometer
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from . import relax_geometry as geometry
from .structure import Atoms, rmsd, unit

SEED = 598833565
KCAL = 418.4
# Symmetry restraint strength in kcal/mol/A^2, ramped up over the first rounds.
SYMMETRY = [2.0, 5.0, 20.0, 50.0, 100.0]
STIFFNESS = np.array([1.0, 0.2, 0.02])  # Scale factor for a restraint loosened 0, 1 or 2 times.
SLACK = np.array([0.0, 0.4, 1.5])
ROUNDS, LAST_REPAIR = 12, 10
ALWAYS, NONBONDED, SOLVENT, SOFT, GUIDE = range(5)  # Force groups. GUIDE pulls toward allowed Ramachandran regions.


def add_hydrogens(atoms, force_field, platform):
    """Add terminal OXT atoms and hydrogens at pH 7, returning (topology, Atoms)."""
    chain, topology, positions = geometry.Chain(atoms), app.Topology(), []
    for k, (starts, ends) in enumerate(zip(~np.r_[False, chain.linked], ~np.r_[chain.linked, False])):
        if starts:
            segment = topology.addChain()
        residue = topology.addResidue(str(chain.residue[k]), segment, id=str(chain.number[k]))
        for i in np.flatnonzero(chain.owner == k):
            topology.addAtom(str(chain.name[i]), app.Element.getBySymbol(str(chain.element[i])), residue)
            positions.append(atoms.xyz[i])
        if ends:
            ca, c, o = atoms.xyz[chain.atoms(k, "CA C O")]
            topology.addAtom("OXT", app.Element.getBySymbol("O"), residue)
            positions.append(c + 1.25 * unit(unit(c - ca) + unit(c - o)))
    topology.createStandardBonds()
    modeller = app.Modeller(topology, np.array(positions) * 0.1 * nanometer)
    modeller.addHydrogens(force_field, pH=7.0, platform=platform)
    rows = [
        (int(atom.residue.id), atom.residue.name, atom.name, atom.element.symbol) for atom in modeller.topology.atoms()
    ]
    return modeller.topology, Atoms(*map(np.array, zip(*rows)), np.array(modeller.positions.value_in_unit(angstrom)))


def repeated(topology, times):
    result = app.Topology()
    for _ in range(times):
        copies = []
        for chain in topology.chains():
            segment = result.addChain()
            for residue in chain.residues():
                copy = result.addResidue(residue.name, segment, residue.id)
                copies += [result.addAtom(atom.name, atom.element, copy) for atom in residue.atoms()]
        for a, b in topology.bonds():
            result.addBond(copies[a.index], copies[b.index])
    return result


def guide_energies(grid):
    """Convert a Ramachandran grid to CMAP energies in kJ/mol at 5-degree spacing."""
    smoothed = sum(
        weight * gaussian_filter(grid, width, mode="wrap") for weight, width in [(1, 2), (3e-2, 10), (1e-3, 30)]
    )
    energy = -4.0 * np.log(smoothed + 1e-6)
    angles = (np.arange(0, 360, 5) + 180.0) % 360 - 180
    return geometry.interpolate(energy - energy.min(), angles[None, :], angles[:, None]).ravel().tolist()


class Patch:
    """OpenMM system containing the chain and its neighboring symmetry mates.

    The first image is the identity.
    """

    def __init__(self, atoms, images, grids, platform):
        force_field = app.ForceField("amber14/protein.ff14SB.xml", "implicit/obc2.xml")
        topology, full = add_hydrogens(atoms, force_field, platform)
        self.chain = chain = geometry.Chain(full, [(a.index, b.index) for a, b in topology.bonds()])
        self.start, self.images = full.xyz, images
        self.loose_ca, self.loose = np.zeros((2, len(chain.number)), int)
        self.free = np.zeros(len(chain.number), bool)

        self.system = system = force_field.createSystem(
            repeated(topology, len(images)),
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=1.0 * nanometer,
            constraints=None,
            removeCMMotion=False,
        )
        self.masses = [system.getParticleMass(i) for i in range(system.getNumParticles())]
        for force in system.getForces():
            if isinstance(force, openmm.NonbondedForce):
                nonbonded = force
                force.setForceGroup(NONBONDED)
            else:
                force.setForceGroup(SOLVENT if "GB" in type(force).__name__ else ALWAYS)

        # Repulsion that stays finite where atoms overlap.
        soft = openmm.CustomNonbondedForce("krep*step(s1+s2-r)*(s1+s2-r)^2")
        soft.addGlobalParameter("krep", 20000.0)
        soft.addPerParticleParameter("s")
        soft.setNonbondedMethod(soft.CutoffNonPeriodic)
        soft.setCutoffDistance(0.45)
        soft.setForceGroup(SOFT)
        for i in range(system.getNumParticles()):
            soft.addParticle([0.44 * max(nonbonded.getParticleParameters(i)[1].value_in_unit(nanometer), 0.1)])
        for i in range(nonbonded.getNumExceptions()):
            soft.addExclusion(*nonbonded.getExceptionParameters(i)[:2])

        # Restraint to the starting positions, flat up to d0. Beyond d0 + dc its force decays, so
        # bonded terms dominate large displacements.
        self.tether = openmm.CustomExternalForce(
            "0.5*k*dc^2*log(1+(max(0, sqrt((x-x0)^2+(y-y0)^2+(z-z0)^2+1e-10)-d0)/dc)^2)"
        )
        self.tether.addGlobalParameter("dc", 0.05)
        for name in "k d0 x0 y0 z0".split():
            self.tether.addPerParticleParameter(name)
        self.tethered = np.flatnonzero(np.tile(chain.heavy, len(images))).tolist()
        for i in self.tethered:
            self.tether.addParticle(i, [1.0, 0.0, 0.0, 0.0, 0.0])

        # Restrain omega to cis before prolines that start cis, and to trans elsewhere.
        step = np.linalg.norm(np.subtract(*chain.backbone(full.xyz, "CA CA-")), axis=1)
        cis = (chain.residue == "PRO") & ((step < 3.3) | ((chain.omega(full.xyz) < 60) & (step < 3.45)))
        peptides = openmm.CustomTorsionForce("kw*(1-cos(theta-t0))")
        peptides.addGlobalParameter("kw", 100.0)
        peptides.addPerTorsionParameter("t0")
        guide, which = openmm.CMAPTorsionForce(), geometry.grid_of(chain, cis)
        guide.setForceGroup(GUIDE)
        for grid in grids:
            guide.addMap(72, guide_energies(grid))
        offsets = range(0, system.getNumParticles(), len(full.xyz))
        for offset in offsets:
            for k in np.flatnonzero(chain.linked) + 1:
                peptides.addTorsion(*(offset + i for i in chain.atoms(k, "CA- C- N CA")), [0.0 if cis[k] else np.pi])
            for k in np.flatnonzero(chain.linked[:-1] & chain.linked[1:]) + 1:
                guide.addTorsion(int(which[k]), *(offset + i for i in chain.atoms(k, "C- N CA C N CA C N+")))

        symmetry = openmm.CustomCompoundBondForce(
            2, "0.5*ksym*((x2-(a11*x1+a12*y1+a13*z1))^2+(y2-(a21*x1+a22*y1+a23*z1))^2+(z2-(a31*x1+a32*y1+a33*z1))^2)"
        )
        symmetry.addGlobalParameter("ksym", SYMMETRY[0] * KCAL)
        for name in "a11 a12 a13 a21 a22 a23 a31 a32 a33".split():
            symmetry.addPerBondParameter(name)
        for offset, image in zip(offsets[1:], images[1:]):
            for i in np.flatnonzero(chain.element != "H").tolist():
                symmetry.addBond([i, offset + i], image.ravel().tolist())

        for force in soft, self.tether, peptides, guide, symmetry:
            system.addForce(force)
        self.integrator = openmm.LangevinMiddleIntegrator(0.0, 20.0, 0.001)
        self.integrator.setRandomNumberSeed(SEED)
        self.context = openmm.Context(
            system, self.integrator, platform, {} if platform.getName() == "CPU" else {"Precision": "mixed"}
        )

    def loosen(self, residues, by):
        residues = geometry.widen(residues, by)
        atoms, ca = residues & (self.loose < 2), residues & (self.loose == 2) & (self.loose_ca < 2)
        self.loose += atoms
        self.loose_ca += ca
        return atoms.any() or ca.any()

    def load(self, xyz, peptide_stiffness, side_stiffness=2.0):
        chain = self.chain
        kinds = [chain.name == "CA", chain.side]
        level = np.where(kinds[0], self.loose_ca[chain.owner], self.loose[chain.owner])
        stiffness = np.select(kinds, [50.0, side_stiffness], 25.0) * STIFFNESS[level] * KCAL
        stiffness[chain.side & (self.free[chain.owner] | (level == 2))] = 0.0
        slack = (np.select(kinds, [0.1, 0.4], 0.15) + SLACK[level]) * 0.1
        rows = np.vstack([np.c_[stiffness, slack, self.start @ image.T * 0.1][chain.heavy] for image in self.images])
        for j, (i, row) in enumerate(zip(self.tethered, rows.tolist())):
            self.tether.setParticleParameters(j, i, row)
        self.tether.updateParametersInContext(self.context)
        self.context.setParameter("kw", peptide_stiffness)
        self.context.setPositions(np.vstack([xyz @ image.T for image in self.images]) * 0.1)

    def positions(self):
        xyz = self.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(angstrom)
        if not np.isfinite(xyz).all():
            raise openmm.OpenMMException("Particle coordinate is NaN.")
        return np.array(xyz).reshape(len(self.images), -1, 3)

    def use(self, *groups):
        self.integrator.setIntegrationForceGroups(sum(1 << group for group in (ALWAYS, *groups)))

    def energy(self):
        state = self.context.getState(getEnergy=True, groups=self.integrator.getIntegrationForceGroups())
        return state.getPotentialEnergy().value_in_unit(kilojoule_per_mole)

    def minimise(self, iterations, tolerance):
        """Minimize in chunks to recover from failed line searches."""
        energy, stalled = self.energy(), 0
        for _ in range(iterations // 250):
            openmm.LocalEnergyMinimizer.minimize(self.context, tolerance, 250)
            before, energy = energy, self.energy()
            stalled = stalled + 1 if before - energy < 1e-5 * abs(energy) + 1.0 else 0
            if stalled == 2:
                break

    def move(self, steps, friction, temperature):
        """Run Langevin dynamics, restoring positions and returning False if unstable."""
        self.integrator.setFriction(friction)
        self.integrator.setTemperature(temperature)
        positions, before = self.context.getState(getPositions=True).getPositions(asNumpy=True), self.energy()
        if temperature:
            self.context.setVelocitiesToTemperature(temperature, SEED)
        else:
            self.context.setVelocities(np.zeros((len(self.masses), 3)))
        try:
            self.integrator.step(steps)
            stable = -np.inf < self.energy() - before < 1e7
        except openmm.OpenMMException:
            stable = False
        if not stable:
            self.context.setPositions(positions)
        return stable

    def set_mobile(self, residues):
        for i, mobile in enumerate(np.tile(residues[self.chain.owner], len(self.images))):
            self.system.setParticleMass(i, self.masses[i] if mobile else 0.0)
        symmetry = self.context.getParameter("ksym")
        self.context.reinitialize()  # Reinitialize so that the new masses take effect.
        self.context.setParameter("ksym", symmetry)

    def untangle(self, xyz, iterations, side_stiffness=2.0):
        self.load(xyz, 100.0, side_stiffness)
        self.use(SOFT, GUIDE)
        self.minimise(iterations, 10.0)
        self.move(2000, 20.0, 0.0)
        self.minimise(iterations, 5.0)
        return self.positions()[0]

    def settle(self, xyz, iterations, guided):
        self.load(xyz, 40.0)
        if guided:
            self.use(NONBONDED, GUIDE)
            self.minimise(750, 10.0)
        self.use(NONBONDED, SOLVENT)
        self.minimise(iterations, 2.0)
        return self.positions()[0]

    def anneal(self, xyz, residues):
        self.set_mobile(residues)
        self.load(xyz, 40.0)
        self.use(NONBONDED, SOLVENT, GUIDE)
        if all(self.move(1500, 5.0, temperature) for temperature in np.linspace(500.0, 100.0, 6).tolist()):
            self.minimise(500, 10.0)
            xyz = self.positions()[0]
        self.set_mobile(np.ones_like(residues))
        return xyz


def touching(xyz, images, others, distance):
    tree = cKDTree(np.vstack([xyz[::2] @ other.T for other in others]))
    return [
        image for image in images if tree.query(xyz[::2] @ image.T, distance_upper_bound=distance)[0].min() < distance
    ]


def relax(atoms, same_half, other_half, grids, platform, seed):
    """Return the relaxed heavy-atom coordinates of a chain.

    `same_half` lists its images in order around the axis, starting with the identity.
    """
    ring = [same_half[k] for k in (0, 1, -1, 2, -2)]
    images = touching(atoms.xyz, same_half[1:] + other_half, ring[:1], 6.0)
    print(
        "Before relaxation (per chain):", geometry.summary(geometry.Chain(atoms), atoms.xyz, images, grids), flush=True
    )
    xyz, mended = geometry.repair_centres(geometry.Chain(atoms), atoms.xyz, tolerance=0.35)
    random.seed(seed)  # OpenMM uses this seed to place the initial hydrogens.
    patch = Patch(atoms._replace(xyz=xyz), ring + touching(atoms.xyz, other_half, ring[:3], 8.0), grids, platform)
    chain, xyz = patch.chain, patch.start
    patch.free |= mended

    for _ in range(3):
        xyz, mended = geometry.repair_centres(chain, patch.untangle(xyz, 1500))
        if mended.any():
            patch.free |= mended
            xyz = patch.untangle(xyz, 1500)
        if not patch.loosen(geometry.strained(chain, xyz, angles=False), 2):
            break

    counts, anneals, changed = [], 0, True
    for done in range(1, ROUNDS + 1):
        patch.context.setParameter("ksym", SYMMETRY[min(done, 4)] * KCAL)
        xyz, mended = geometry.repair_centres(chain, patch.settle(xyz, 4000 if done == 1 else 2500, guided=changed))
        if mended.any():
            patch.free |= mended
            patch.loosen(mended, 1)
            xyz = patch.settle(patch.untangle(xyz, 500, side_stiffness=0.0), 2500, guided=True)
        print(f"After round {done}:", geometry.summary(chain, xyz, images, grids), flush=True)
        counts.append(len(geometry.clashes(chain, xyz, images)))

        changed = False
        if done <= LAST_REPAIR:
            stuck, wrong = geometry.pierced(chain, xyz, images), geometry.outliers(chain, xyz, grids)
            if done > 1:
                hard = geometry.clashes(chain, xyz, images, 2.6, 2.2)
                stuck |= chain.residues_of(hard[chain.side[hard]])
            if stuck.any():
                patch.free |= stuck
                xyz, changed = patch.untangle(geometry.rebuild_side_chains(chain, xyz, stuck, images), 500), True
            else:
                changed = patch.loosen(geometry.strained(chain, xyz, angles=True), 1)
                if wrong.any() and anneals < 3:
                    patch.loose += geometry.widen(wrong, 1) & (patch.loose < 2)
                    patch.loose_ca += geometry.widen(wrong, 1) & (patch.loose_ca < 1)
                    xyz, changed = (
                        patch.anneal(xyz, geometry.surroundings(chain, xyz, geometry.widen(wrong, 2), images)),
                        True,
                    )
                    anneals += 1

        if done >= 3 and not changed and not mended.any() and abs(counts[-1] - counts[-2]) <= max(2, 0.05 * counts[-2]):
            copies = patch.positions()[:, chain.element != "H"]
            if max(rmsd(copies[k] @ ring[k], copies[0]) for k in (1, 2)) < 0.05:
                break
    return xyz[chain.heavy]
