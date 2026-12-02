# pyrebel
A pure python library that implements abstraction of data.<br><br>
<img src="https://github.com/ps-nithin/pyrebel/raw/f5319cf6d9fbc6c678f3a1038af09c5b84fa97ca/images/animation.gif"></img>

# Installation
## From PyPI
```python3 -m pip install --upgrade pyrebel```
## From source
```git clone https://github.com/ps-nithin/pyrebel```<br>
```cd pyrebel```<br>
```python3 -m pip install .```<br>

# Running demo programs
Demo programs are located in 'demo/' directory.<br>
```cd demo/```

## 1. Image abstraction demo
Usage:<br>
```python3 pyrebel_main.py --input <filename.png>```<br>
Optional arguments<br>
```--abs_threshold <value>``` Selects the threshold of abstraction. (Defaults to -1, which sets per blob threshold based on the size of the blob.)<br><br>
For example,<br>
```python3 pyrebel_main.py --input images/abc.png --abs_threshold 10```<br>
The output is written to 'output.png'<br><br>
To write layers to file use the following,<br>
```python3 pyrebel_main_layers.py --input images/abc.png```<br>
This will save the files as layer-3.png, layer-4.png etc.

## 2. Edge detection demo
This is a demo of edge detection achieved using data abstraction.<br>
Usage:<br>
```python3 pyrebel_main_edge.py --input <filename>```<br><br>
For example,<br>
   ```python3 pyrebel_main_edge.py --input images/wildlife.jpg```<br><br>
   The output is written to 'output.png'.
   Below is a sample input image,<br><br>
   <img src="https://github.com/ps-nithin/pyrebel/raw/c3ee0182aa5646a834d1e8c1f18c30d5bacd378d/images/small_wildlife.jpg"></img><br>Below is the output image,<br><br><img src="https://github.com/ps-nithin/pyrebel/raw/223e442aa8cdc34972f5c37d7a91240f725b7beb/images/output_wildlife.png"></img><br><br>
   See how edge detection works <a href="docs/edge_detection.md">here</a><br>

## 3. 2D sketch demo
This is a demo of 2D sketch formation using data abstraction.<br>
Usage:<br>
```python3 pyrebel_main_vision.py --input <filename>```<br><br>
Optional arguments for tweaking the result,<br>
   1. ```--edge_threshold <value>``` Selects the threshold of edge detection.(Defaults to 5)
   2. ```--abs_threshold <value>``` Selects the threshold of output abstraction. (Defaults to 10)
   3. ```--bound_threshold <value>``` Selects the threshold of boundary size. (Defaults to 100)<br><br>

For example,<br>
```python3 pyrebel_main_vision.py --input images/lotus.jpg```<br><br>
Below is a sample input image,<br><br>
<img src="https://github.com/ps-nithin/pyrebel/raw/0ffc49de07c814862d26468ccf95e34a3afba50b/images/small_lotus.jpg"></img><br>Below is the output image,<br><br><img src="https://github.com/ps-nithin/pyrebel/raw/25212f87e81954a884a80386bea1bb46e931cfe6/images/output_lotus.png"></img>
## 4. Abstract painting 
This is a demo of abstract painting using data abstraction. The output of edge detection is painted to obtain the desired output.<br>
Usage:<br>
```python3 pyrebel_main_paint.py --input <filename>```<br><br>
Optional arguments for tweaking the result,<br>
   1. ```--edge_threshold <value>``` Selects the threshold of edge detection. (Defaults to 10).
   2. ```--paint_threshold <value>``` Selects the threshold of painting. (Defaults to 5).
   3. ```--block_threshold <value>``` Selects the threshold of block size. (Defaults to 20).
   4. ```--scale_factor <value>``` Selects the scale of the output image. (Defaults to 1.0).<br><br>
For example,<br>
Running ```python3 pyrebel_main_paint.py --input images/elephant.jpg --edge_threshold 10 --block_threshold 50 --paint_threshold 2 --scale_factor 0.5```<br><br>
Below is the sample input image,<br><br>
<img src="https://github.com/ps-nithin/pyrebel/raw/4ad41676cdc3dde417e0bcc1cedad2b597f57fba/images/small_elephant.jpg"></img><br>Below is the output image,<br><br><img src="https://github.com/ps-nithin/pyrebel/raw/0b2e226a716097ad0839bfdd0d097dcad3b09633/images/output_elephant2.png"></img>

## 5. Abstract focusing
This is a demo of abstract focusing done using data abstraction. It tries to mimic eye movements / saccades / glance.<br>
Usage:<br>```python3 pyrebel_main_edge_join_pan.py --input images/lotus.jpg```<br><br>
You can use keyboard shortcuts to drive focus and movements. `Arrow` keys for movements, `plus / minus` keys for focus, `t` / `shift+t` for edge threshold and `j` / `shift+j` for join threshold.<br>

Optional arguments,<br>
   1. ```--camera 1``` Selects camera as input source. (Input `csi_pipeline` / `usb_pipeline` to `Gst.parse_launch()` as required).
   2. ```--output_resolution <value>``` Selects the output resolution. (Defaults to 600).<br>

(Note: Make sure that the dimensions of the input image (camera or file) is greater than `--output_resolution`).
The output is written to 'output_joined.png'.

## 6. Pattern recognition demo
This is a demo of pattern recognition achieved using data abstraction.<br>
1. Learning<br>
   Usage: ```python3 pyrebel_main_learn_multiple.py --learn /path/to/image/directory/```<br>
   For example running
   ```python3 pyrebel_main_learn_multiple.py --learn images/train-hand/``` learns all the images in the directory and links the filename with the signatures.<br><br>
3. Recognition<br>
   Usage: ```python3 pyrebel_main_learn_multiple.py --recognize <filename>```<br>
   For example running
   ```python3 pyrebel_main_learn_multiple.py --recognize images/recognize.png``` displays the symbols recognized in the file 'images/recognize.png'.<br><br>

Optional arguments,
   1. ```--abs_threshold <value>``` Selects the threshold of abstraction. (Defaults to -1, which sets per blob threshold based on the size of the blob.)<br>
   
The output is written to 'output_text.png'. To reset the knowledge base just delete file 'know_base.pkl' in the current working directory.<br>
See how the program learns and recognizes patterns <a href="docs/sign.MD">here</a><br>

## 6.1 Pattern recognition with focusing
This is a demo of pattern recognition combined with focusing.<br>
Usage:<br>```python3 pyrebel_main_learn_multiple_edge_pan.py --camera 1```<br><br>
You can use keyboard shortcuts to drive focus, movements and activate learning mode. `Arrow` keys for movements, `plus / minus` keys for focus, `t` / `shift+t` for edge threshold and `l` key for activating learning mode. On activating learning mode you can see the learned patterns in 'inside.png'.<br>

Optional arguments,<br>
   1. ```--input <filename>``` Selects file as input source.
   3. ```--output_resolution <value>``` Selects the output resolution. (Defaults to 600).<br>   

(Note: Make sure that the dimensions of the input image (camera or file) is greater than `--output_resolution`).
The output is written to 'output_text.png'.

## 7. Abstract motion
This is a demo of obtaining abstract motion data `[[angle1,distance1],[angle2,distance2],...]` from boundaries.<br>
Usage:<br>```python3 pyrebel_main_motion.py --input images/shapes/rectangle.png```<br><br>


# Docs <a href="https://github.com/ps-nithin/pyrebel/blob/main/docs/DOCS.md">here</a>
# Read more <a href="https://github.com/ps-nithin/pyrebel/blob/main/docs/intro-r2.pdf">here</a>
# Let the data shine!
