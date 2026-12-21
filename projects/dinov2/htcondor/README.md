# Running the experiment on the OSPool (HTCondor)

The experiment: a **randomly initialised** DINOv2 ViT-L at **patch size 7**, scored leave-one-scene-out on the
13 road scenes, **without** pretraining and **with** self-supervised pretraining on the unlabeled PCA tiles.

| job (row of `runs.txt`) | mode | what it does |
|---|---|---|
| `random_nopretrain_ps7_s0` | `random` | random weights, no training at all, then scored |
| `scratch_pretrain_ps7_s0` | `scratch` | `pretrain_ssl.py --from-scratch` on the tiles, then those weights are scored |

Both give the usual results: per-scene folders, `loss.png`, `val_loss.png`, the average loss plots,
`metrics_all_scenes.png` (mean ± std over scenes) and the workbook `<name>.xlsx`, all in `results_<name>.tar.gz`.

## 1. Bundle (on the laptop, from `projects/dinov2`)

```bash
bash htcondor/make_bundle.sh            # patch-7 scenes: data/hs_bench_road_hf_ps7, tiles: ~/Downloads/pca_tiles
```

It writes `htcondor/dist/` (about 250 MB): the code, the prepared scenes, the unlabeled tiles, `run_job.sh`,
`dinov2_loso.sub`, `runs.txt`, an empty `logs/`. The patch size comes from the scenes, so the patch-7 folder
makes it a patch-7 experiment. Line endings are forced to LF (a Windows checkout has CRLF, which breaks the scripts on Linux).

## 2. Submit (on the access point)

```bash
scp -r htcondor/dist cassius.henderson@ap40.uw.osg-htc.org:dinov2_job
ssh cassius.henderson@ap40.uw.osg-htc.org
cd dinov2_job && condor_submit dinov2_loso.sub
condor_q                          # state;  condor_q -better-analyze <id> if a job stays idle
```

Results land next to the submit file as `results_<name>.tar.gz`; logs are in `logs/<name>.{out,err,log}`.
`tar xzf results_<name>.tar.gz` and copy the folder back. The job's last lines say `status 0` on success.
A failed job still returns what it produced, plus `STATUS.txt`.

More runs (other seeds, other decoder epochs): add rows to `runs.txt`
(`name, mode, seed, decoder epochs, min GPU memory in MB, Medium|Long`). Run with a different patch size by
bundling a different prepared-scenes folder.

## What is and is not verified

- **Verified (locally, no HTCondor):** `make_bundle.sh`, then `run_job.sh <name> random ...` in a clean scratch
  directory: unpack, scoring, workbook, `results_<name>.tar.gz` with status 0 (on 3 scenes at patch 14), and
  the failure path (a missing input still returns a results file).
- **Not verified:** `condor_submit` itself (HTCondor is not on the laptop), the container pull, and the whole
  `scratch` mode. SSL needs xformers and NCCL, which the Windows laptop does not have, and an 8 GB GPU cannot hold
  a ViT-L/7 SSL run. Expect to iterate on the first `scratch` submission using `logs/*.err`.

## Things to know before the `scratch` job

- **GPU memory.** Patch 7 has 4x the tokens of patch 14, so SSL is far heavier than the 7.6 GB (batch 8) measured
  at patch 14 on the T4. `runs.txt` asks for a GPU with at least 40 GB (A100 or better). If the job runs out of
  memory, lower `SSL_BATCH` in `dinov2_loso.sub` (`environment = "SSL_BATCH=4"`).
- **Time.** The from-scratch schedule is 10,000 iterations (`configs/ssl_scratch_vitl14.yaml`). Speed at patch 7 on
  an A100 has not been measured; budget many hours (`Long` = up to 40 h). OSPool jobs can be evicted, and this job
  does not resume: an eviction restarts the SSL run from zero. If that is a concern, shorten the schedule in
  `configs/ssl_scratch_vitl14.yaml` (keep `optim.epochs` >= `teacher.warmup_teacher_temp_epochs`, 30).
- **The pretrained weights are not sent back.** `model_final.rank_0.pth` is gigabytes, so it stays on the worker
  and is lost when the job ends; only the scores, plots and `ssl_training_metrics.json` come back. To keep the
  weights, write them to the OSDF with a `transfer_output_remaps` rule (not set up here).
- **Python packages.** The job installs what the stock PyTorch image lacks with `pip` (matplotlib, scikit-learn,
  XlsxWriter; for SSL also omegaconf, fvcore and `xformers==0.0.32.post2`, installed `--no-deps` so torch is not
  replaced). That needs outbound internet on the worker. If a job log says `pip install ... failed`, build
  `htcondor/Dockerfile`, push it to a registry, and put its `docker://` name in `container_image`.
- **GPU requirement line.** `require_gpus` in `dinov2_loso.sub` asks for compute capability >= 7.0, a driver that
  supports CUDA 12.6 and `$(gpu_mem)` MB. If jobs stay idle, relax it (`condor_q -better-analyze`).
