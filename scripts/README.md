# Model Conversion Scripts

Note: Python 3.9 must be used (probably, that's just what I had to use for things to work for me).

```sh
python3.9 -m venv env
source env/bin/activate
pip install torch==2.5.0 coremltools
```

## Waifu2x

```sh
# get models
wget https://github.com/nagadomi/nunif/releases/download/0.0.0/waifu2x_pretrained_models_20250502.zip
unzip waifu2x_pretrained_models_20250502.zip
# get dependencies
git clone git@github.com:nagadomi/nunif.git
pip install Pillow torchvision
# run conversion
python waifu2x_upconv7_convert.py pretrained_models/upconv_7
```

## Real-ESRGAN (and others, with spandrel)

Model files can be found [here](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md).

```sh
pip install spandrel
python spandrel_convert.py path/to/model.pth
```

## AnimeVideo-v3 and Anime4K

Downloads the source weights (pinned and checksummed) and writes both `.mlpackage` files.

```sh
pip install torch==2.6.0 coremltools==8.3.0 numpy==1.26.4
python anime_convert.py --out out
```
