FROM continuumio/miniconda3

RUN apt-get update -y 
RUN apt-get install nano unzip curl -y

ENV HOME=/home

WORKDIR $HOME/app

COPY requirements.txt requirements.txt
RUN pip install -r requirements.txt

COPY . /home/app

CMD ["python", "model.py"]