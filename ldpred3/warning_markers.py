"""Stable, lowercase fragments consumed by sibling warning classifiers.

Keep prose around these fragments free to improve. Changing a marker is a
contract change: readers of persisted warnings still need the old spelling.
The live-output tests exercise every marker at its emitting boundary.
"""

DO_NOT_INTERPRET = "do not interpret"
DOUBTFUL_AGREEMENT = "doubtful agreement"
PROVISIONAL = "provisional"
RHAT_UNDEFINED = "r-hat is undefined"
NO_BETWEEN_CHAIN = "no between-chain"
AF_ANTI_CORRELATED = "anti-correlated"
AF_SAFETY_LIMIT = "safety limit"
AF_CONCORDANCE_GUARD = "concordance guard"

CRITICAL_MARKERS = (DO_NOT_INTERPRET,)
ATTENTION_MARKERS = (DOUBTFUL_AGREEMENT, PROVISIONAL, RHAT_UNDEFINED,
                     NO_BETWEEN_CHAIN, AF_ANTI_CORRELATED, AF_SAFETY_LIMIT,
                     AF_CONCORDANCE_GUARD)
