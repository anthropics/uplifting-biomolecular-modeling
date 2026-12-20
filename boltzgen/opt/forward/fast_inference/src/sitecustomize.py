try:
    import bg_hook
except Exception as _e:
    import sys

    print('failed to import bg_hook:', repr(_e), file=sys.stderr)
