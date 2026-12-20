# From ColabDesign's colabdesign/af/prep.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): cut down to a
# simpler `_prep_model`, for the tests.
"""Test stub of `colabdesign.af.prep` for the `_prep_model` replacement in nosub.py."""

import copy


def copy_dict(d):
    return copy.deepcopy(d)


class _af_prep:
    def _prep_model(self, **kwargs):
        self._cfg.model.global_config.subbatch_size = None
        self._model = self._get_model(self._cfg)
        if sum(self._lengths) > 384:
            self._cfg.model.global_config.subbatch_size = 4
            self._model["fn"] = self._get_model(self._cfg)["fn"]
        self._opt = copy_dict(self.opt)
        self.restart(**kwargs)
