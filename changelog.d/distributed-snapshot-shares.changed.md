### Changed — Full field snapshots of a several-device run are one copy, not one per GPU (#PR)

`run(devices=..., snapshot=...)` and `forward(distributed=True, snapshot=...)` kept all recorded frames on every GPU.
When the number of devices divides the x cells, each device now keeps only its own x cells of the frames. Otherwise
the frames are joined in host memory and returned on the CPU device. On two GPUs with 4.4 GB of frames, the peak per
GPU falls from 7.0 to 2.5 GB (uniform mesh) and from 9.4 to 2.6 GB (graded mesh). Shapes and values stay the same.
The time loop also writes all monitor records into the memory of their starting arrays when nothing is traced.
Slices and runs on several processes keep their placement. So do uneven x cells in a traced run or without a CPU
backend. Code that read one device's shard as the whole record can restore it with
`jax.device_put(frames, NamedSharding(mesh, PartitionSpec()))`.
