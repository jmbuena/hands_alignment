#!/bin/bash
echo 'Using Docker to start the container and run tests ...'
sudo docker build --force-rm --ssh default=$HOME/.ssh/id_rsa -t hands_alignment_image .
sudo docker run --name hands_alignment_container --rm --gpus all -it -d hands_alignment_image bash
sudo docker exec -w /home/username/hands_alignment hands_alignment_container python test/hands_alignment_test.py --input-data test/example.tif --database 300wlp --gpu 0 --regressor encoder --backbone resnet50 --save-image
echo 'Transferring data from docker container to your local machine ...'
mkdir -p output
sudo docker cp hands_alignment_container:/home/username/conda/envs/hands/lib/python3.10/site-packages/pcr_framework/output/images/. output/
sudo chown -R "${USER}":"${USER}" output
sudo docker rm -f hands_alignment_container
sudo docker image rm hands_alignment_image
sudo docker builder prune -a -f