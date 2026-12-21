import ast


def code_of(source):
    """Return Python source without comments, docstrings or indentation."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node) is not None:
            node.body[0] = ast.Pass()
    return "\n".join(line.strip() for line in ast.unparse(tree).replace("'", '"').splitlines())
