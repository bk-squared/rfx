### Fixed — A several-device run no longer keeps whole final fields, a second set of starting fields or unread material arrays on each GPU (#PR)

When the x cells do not divide by the number of devices, `run(devices=...)`
joins the six final fields in host memory and returns them on the CPU device.
Before, every GPU held all six. Traced final fields, runs on several processes
and sessions without a CPU backend keep their placement. On a uniform grid the
time loop writes into the memory of its starting fields when nothing prepared
is traced. On a graded grid only the material arrays the loop reads are placed
on the GPUs. Values and shapes stay the same. On two GPUs four measured models
need 0.45 to 0.55 of the one-GPU peak on each GPU. Before, three of them needed
0.61 to 0.96.
