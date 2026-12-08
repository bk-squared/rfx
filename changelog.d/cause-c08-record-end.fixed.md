### Fixed — one record-end accuracy judgement across readers (#PR)

Record-end accuracy judgements now share the realized applied drives and
returned-bin delivery masks across run, settling, far-field, and optimization
readers. Results expose RecordEnd with per-bin reasons and per-record arrival;
withheld NaN S bins are excluded from accuracy headlines. Decay caps and
unjudged field outputs emit scoped AccuracyWarnings. Solver values and stopping
triggers are unchanged. Ring-down retains its own report-based judged_status;
gradient record checks remain optional and preserve the caller's tolerance.
