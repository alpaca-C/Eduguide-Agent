"""Source-agnostic study notes.

A note is a standalone record: it names its source (today an imported
document) and the user's own requirements, but there is no one-to-one or
one-to-many structure tying it to a document.  One document can therefore
back many notes, and a note keeps working if the document layer changes.

The engine reads the chunks that were actually imported (no re-parsing),
summarises chapter by chapter, then assembles or refines one Markdown note.
Video notes still live in ``src.video`` and will be migrated onto this
package later.
"""
