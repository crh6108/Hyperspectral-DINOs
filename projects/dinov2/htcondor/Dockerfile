# OPTIONAL. Only needed if the OSPool workers you land on have no outbound internet, so run_job.sh
# cannot pip-install the extra packages it needs. This is the stock PyTorch image plus all of them.
#
#   docker build -t <dockerhub-user>/eodino:1 htcondor/
#   docker push  <dockerhub-user>/eodino:1
# then in dinov2_loso.sub:   container_image = docker://<dockerhub-user>/eodino:1
FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

RUN pip install --no-cache-dir \
      "numpy>=1.26" "scipy>=1.11" "scikit-learn>=1.4" "pillow>=10.0" \
      "matplotlib>=3.8" "XlsxWriter>=3.1" \
      omegaconf fvcore \
 && pip install --no-cache-dir --no-deps "xformers==0.0.32.post2"
# xformers goes in with --no-deps on purpose: it must not replace the image's torch 2.8.0.
