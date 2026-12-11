docker run -itd --name lora_pr_base \
--shm-size 50g \
--device=/dev/davinci0 \
--device=/dev/davinci1 \
--device=/dev/davinci2 \
--device=/dev/davinci3 \
--device=/dev/davinci4 \
--device=/dev/davinci5 \
--device=/dev/davinci6 \
--device=/dev/davinci7 \
--device=/dev/davinci_manager \
--device=/dev/hisi_hdc \
--device=/dev/devmm_svm \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
-v /data/models:/data/models \
-v /data/lab-shared:/data/lab-shared \
-v /data/glm53-handover:/data/glm53-handover \
--user root \
--entrypoint /bin/bash \
--net=host \
--privileged \
2a1266ec2d3f

