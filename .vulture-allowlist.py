# Vulture allowlist — names that are unused as variables but required
# by external API contracts (decorator signatures, dunder protocols,
# ABI flags) and therefore cannot be removed.
#
# Format: each name is referenced via ``_.<name>`` so vulture treats it
# as "used". Add a comment per group explaining the contract.

_.param

_.exc_tb

_.fused_mode4

_.has_kinship
