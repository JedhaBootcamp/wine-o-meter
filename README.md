# Project deployment

## Running locally

Install the virtual environment:

```shell
docker build . -t jedha/wine-o-meter

docker run -p 7860:7860 \
-e PORT=7860 \
jedha/wine-o-meter
```

Then go to:

* `http://localhost:7860`
