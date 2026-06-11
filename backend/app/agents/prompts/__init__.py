"""Versioned prompt constants, one module per agent (Section 4.9).

Prompts live as Python constants so the prompt *version* string can be attached
to trace metadata (Langfuse segments quality by prompt version, Section 12).
Every system prompt follows the five-block structure pinned by Section 4.9:
Role, Task, Constraints (closed vocabularies restated inline), Output contract
("respond only via the provided schema"), Grounding rules.
"""

from __future__ import annotations
