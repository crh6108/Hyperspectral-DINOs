"""
Offline tests for the AWS helpers: a fake S3 client stands in for boto3, so NOTHING touches
the network. (Real S3 behaviour -- credentials, bucket permissions, GovCloud endpoints -- still
needs a run when the team's AWS is back; see the list at the end of the cleanup notes.)

  python tests/test_aws_offline.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eodino import aws  # noqa: E402


class FakeS3:
    """Records upload_file / download_file calls instead of talking to AWS."""

    def __init__(self):
        self.uploads, self.downloads = [], []

    def upload_file(self, local, bucket, key):
        self.uploads.append((Path(local).name, bucket, key))

    def download_file(self, bucket, key, local):
        self.downloads.append((bucket, key))
        Path(local).write_text("x")


def make_run(root: Path):
    for rel in ["Salinas/metrics.json", "Salinas/Salinas.png", "run.xlsx", "model_final.rank_0.pth",
                "ckpt/eval/teacher.pth"]:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("data")


def test_files_to_push_filters_and_excludes():
    with tempfile.TemporaryDirectory() as t:
        make_run(Path(t))
        names = lambda **k: sorted(p.name for p in aws.files_to_push(t, **k))   # noqa: E731
        assert len(names()) == 5
        assert names(exclude=("*.pth",)) == ["Salinas.png", "metrics.json", "run.xlsx"]
        assert names(pattern="*.json") == ["metrics.json"]
        assert names(pattern="model_final.rank_0.pth") == ["model_final.rank_0.pth"]
        assert names(exclude=("*.pth", "*.png")) == ["metrics.json", "run.xlsx"]


def test_upload_dir_uses_one_client_and_keeps_the_tree():
    fake, built = FakeS3(), []
    real_s3 = aws.s3
    aws.s3 = lambda cfg=None: built.append(1) or fake            # count how many clients get built
    try:
        with tempfile.TemporaryDirectory() as t:
            make_run(Path(t))
            n = aws.upload_dir(t, "s3://bkt/crh6108/results/run1/", pattern="*", exclude=("*.pth",))
    finally:
        aws.s3 = real_s3
    assert n == 3 and len(fake.uploads) == 3
    assert len(built) == 1, f"built {len(built)} S3 clients, expected 1"
    keys = sorted(k for _, _, k in fake.uploads)
    assert keys == ["crh6108/results/run1/Salinas/Salinas.png",
                    "crh6108/results/run1/Salinas/metrics.json",
                    "crh6108/results/run1/run.xlsx"]
    assert {b for _, b, _ in fake.uploads} == {"bkt"}


def test_upload_dir_with_nothing_to_send_builds_no_client():
    built = []
    real_s3 = aws.s3
    aws.s3 = lambda cfg=None: built.append(1) or FakeS3()
    try:
        with tempfile.TemporaryDirectory() as t:
            assert aws.upload_dir(t, "s3://bkt/x") == 0
    finally:
        aws.s3 = real_s3
    assert not built


def test_resolve_labels_local_paths_never_touch_s3():
    real_s3 = aws.s3
    aws.s3 = lambda cfg=None: (_ for _ in ()).throw(AssertionError("S3 must not be used for local paths"))
    try:
        assert aws.resolve_labels("data/hs_bench/Salinas/labels") == Path("data/hs_bench/Salinas/labels")
        assert aws.resolve_labels("C:/some/file.npy") == Path("C:/some/file.npy")
    finally:
        aws.s3 = real_s3


def test_resolve_labels_s3_file_downloads_into_dest():
    fake = FakeS3()
    real_s3 = aws.s3
    aws.s3 = lambda cfg=None: fake
    try:
        with tempfile.TemporaryDirectory() as t:
            p = aws.resolve_labels("s3://bkt/crh6108/labels/Salinas_gt.mat", dest=t)
            assert p == Path(t) / "Salinas_gt.mat" and p.exists()
    finally:
        aws.s3 = real_s3
    assert fake.downloads == [("bkt", "crh6108/labels/Salinas_gt.mat")]


def test_config_uris_come_from_env_defaults():
    cfg = aws.AwsConfig()
    assert cfg.uri("results", "run1") == f"s3://{cfg.bucket}/crh6108/results/run1"
    assert cfg.pca_uri().endswith("crh6108/pca_tiles")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
