"""Compatibility entry point for the 90 static scenes predating the motions field."""
from . import vault_review
from .prism_review import review,read
from .prism_eval import check


def summarize():
    check()
    static={row['scene']['name'] for row in read('regression')['rows'] if 'motions' not in row['scene']}
    assert len(static)==90
    original=vault_review.resolved

    def resolved(row,index):
        # Old fixed courses use exactly the same empty default in Rig.
        # Only the optional legacy local-clearance report needs the field.
        if 'motions' not in row['scene']:
            assert row['scene']['name'] in static
            row=dict(row,scene=dict(row['scene'],motions=[]))
        return original(row,index)

    vault_review.resolved=resolved
    try:review()
    finally:vault_review.resolved=original
    check()


if __name__=='__main__':summarize()
