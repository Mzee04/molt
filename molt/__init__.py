"""Molt: an agent that trains its own cheaper model from its own mistakes.

The agent answers with a cheap model first. A verifier checks every answer.
When the cheap model fails, a big model takes over and the failure is kept.
Kept failures become training data for Adaption's AutoScientist. The trained
model replaces the cheap one only if it wins on held-out cases it never saw,
and Molt rolls it back if its live failure rate climbs.
"""

__version__ = "0.1.0"
