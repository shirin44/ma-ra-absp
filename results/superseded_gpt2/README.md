# Superseded: do not report

This pilot run (2026-11-30, git 65a8880) used the gpt2 proxy with fixed 480-token chunks. The published
ABSP paper uses DistilGPT2 with chunks cut at word boundaries. No report was generated from these files, and
the decisions in them were not looked at before the replacement run. The temperature (3.202) was visible in the log.
