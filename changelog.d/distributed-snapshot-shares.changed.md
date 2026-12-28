### Changed — Full field snapshots of a several-device run are one copy, not one per GPU (#PR)

`run(devices=..., snapshot=...)` and `forward(distributed=True, snapshot=...)`
kept all recorded frames on every GPU, so the frames had to fit on one. When
the number of devices divides the x cells, each device now keeps only its own
x cells of the frames. Otherwise the frames are joined in host memory and
returned on the CPU device. The time loop writes all monitor records into the
memory of their starting arrays when nothing prepared is traced. Shapes and values stay the same. Slices, traced
runs whose x cells do not divide, and runs on several processes keep their
placement. Code that read one device's shard as the whole record can restore
it with `jax.device_put(frames, NamedSharding(mesh, PartitionSpec()))`.
