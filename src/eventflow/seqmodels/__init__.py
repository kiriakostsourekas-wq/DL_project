"""Deep sequence models: they read the raw event stream and learn their own
history representation, in contrast to the hand-built history features used by
the classical models."""

from .trainer import SequenceModel

__all__ = ["SequenceModel"]
