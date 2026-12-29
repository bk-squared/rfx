### Fixed — Several devices judge the settling of S-parameters by the port records (#PR)

- `run(devices=...)` on a uniform mesh now gives `settling_db` and `settling_witness` of one device for lumped and wire ports.
  With two or more driven ports, or one lumped port and `s_param_n_steps`, the verdict came from the model's point probes in
  the run that drives all ports together. A record that one device rejects could pass without a warning (#2030).
- S-parameters do not change. A run on 2.3.1 or earlier that was accepted by its `settling_db` on several devices needs its
  record length checked on one device.
- A model without a point probe now gets a verdict from its ports. Before, its status was `absent`.
