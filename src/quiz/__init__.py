"""Quiz generation: a document in, an editable question set out.

Like notes, a quiz is a standalone record linked to its document only by
``source``; the document layer stays independent.  S1 covers generation,
per-question replacement/deletion and export.  S2 adds deterministic
practice grading (``grading``) and the mistake book (``practice``).
"""
