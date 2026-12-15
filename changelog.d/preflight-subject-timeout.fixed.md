### Fixed — Preflight propagates timeouts while identifying affected objects and regions (#PR)

- A timeout while attaching a subject or grid region now raises `TimeoutError`
  instead of returning an incomplete finding. Other annotation failures still
  preserve the finding's code, severity and message.
