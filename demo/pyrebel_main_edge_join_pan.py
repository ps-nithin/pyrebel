# Copyright (C) 2024-2025 Nithin PS.
# This file is part of Pyrebel.
#
# Pyrebel is free software: you can redistribute it and/or modify it under the terms of 
# the GNU General Public License as published by the Free Software Foundation, either 
# version 3 of the License, or (at your option) any later version.
#
# Pyrebel is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; 
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR 
# PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with Pyrebel.
# If not, see <https://www.gnu.org/licenses/>.
#

# This demo is similar to `pyrebel_main_edge_join.py` but here it crops the input image
# at user defined positions and scales it to a fixed size of `OUTPUT_RESOLUTION`, which 
# is then used to find smooth and continuous edges.
#

import numpy as np
from numba import cuda
from PIL import Image
import argparse,time,math
from pynput import keyboard
from pyrebel.preprocess import Preprocess
from pyrebel.abstract import Abstract
from pyrebel.edge import Edge
from pyrebel.learn import Learn
from pyrebel.utils import *

def paint_edges(img_array_rgb,edges,block_threshold,paint_threshold):
    img_array_rgb_d=cuda.to_device(img_array_rgb)
    edges_img_d=cuda.to_device(edges)
    block_img=img_array_rgb
    block_img_d=cuda.to_device(block_img)
    threadsperblock=(16,16)
    blockspergrid_x=math.ceil(edges.shape[0]/threadsperblock[0])
    blockspergrid_y=math.ceil(edges.shape[1]/threadsperblock[1])
    blockspergrid=(blockspergrid_x,blockspergrid_y)
    
    k=0
    while 1:
        n=block_threshold
        while 1:
            draw_blocks_edges[blockspergrid,threadsperblock](img_array_rgb_d,edges_img_d,block_img_d,n)
            cuda.synchronize()
            if n<2:
                break
            n-=1
            img_array_rgb_d=cuda.to_device(block_img_d.copy_to_host())
        k+=1
        print("painting",k,"/",paint_threshold,end='\r')
        if k==paint_threshold:
            print()
            break        
    block_img_h=block_img_d.copy_to_host()
    return block_img_h

@cuda.jit
def clone_image_rgb(img_array_orig,image_to_clone,img_cloned,color):
    """Draws pixels in 'image_to_clone' with color '255' to 'img_cloned' with the color of corresponding pixels in 'img_array_orig'"""
    
    r,c=cuda.grid(2)
    if r>0 and r<img_array_orig.shape[0] and c>0 and c<img_array_orig.shape[1]:
        if image_to_clone[r][c]==color:
            img_cloned[r][c][0]=img_array_orig[r][c][0]
            img_cloned[r][c][1]=img_array_orig[r][c][1]
            img_cloned[r][c][2]=img_array_orig[r][c][2]
            #cuda.atomic.add(count,0,1)

@cuda.jit
def join_edges(edges_d,out_image_d,threshold,color):
    r,c=cuda.grid(2)
    if threshold<r<edges_d.shape[0]-threshold-1 and threshold<c<edges_d.shape[1]-threshold-1 and edges_d[r][c]==color:
        if edges_d[r-1][c]!=0 and edges_d[r+1][c]!=0 and edges_d[r][c-1]!=0 and edges_d[r][c+1]!=0 and edges_d[r-1][c-1]!=0 and edges_d[r-1][c+1]!=0 and edges_d[r+1][c-1]!=0 and edges_d[r+1][c+1]!=0:
            return
        for rrr in range(r-threshold,r+threshold+1):
            for ccc in range(c-threshold,c+threshold+1):
                if rrr<r:
                    continue
                if rrr==r and ccc<=c:
                    continue
                dr=rrr-r
                dc=ccc-c
                if dr*dr+dc*dc>threshold*threshold:
                    continue
                if edges_d[rrr][ccc]==color:
                    #if edges_d[rrr-1][ccc]==edges_d[rrr+1][ccc]==color or edges_d[rrr][ccc-1]==edges_d[rrr][ccc+1]==color:
                    #    return
                    found_wall=False
                    x=c
                    y=r
                    cc=ccc
                    rr=rrr
                    dx=abs(x-cc)
                    dy=abs(y-rr)
                    sx=1 if cc<x else -1
                    sy=1 if rr<y else -1
                    err=dx-dy
                    while True:                        
                        if cc==x and rr==y:
                            break
                        e2=2*err
                        if e2>-dy:
                            err-=dy
                            cc+=sx
                        elif e2<dx:
                            err+=dx
                            rr+=sy
                        if edges_d[rr][cc]!=0 and edges_d[rr][cc]!=color:
                            found_wall=True
                            break
                    if found_wall:
                        continue
                    x=c
                    y=r
                    cc=ccc
                    rr=rrr
                    dx=abs(x-cc)
                    dy=abs(y-rr)
                    sx=1 if cc<x else -1
                    sy=1 if rr<y else -1
                    err=dx-dy
                    while True:
                        out_image_d[rr][cc]=color
                        if cc==x and rr==y:
                            break
                        e2=2*err
                        if e2>-dy:
                            err-=dy
                            cc+=sx
                        elif e2<dx:
                            err+=dx
                            rr+=sy

def crop_center(img, crop_width, crop_height, pos_r, pos_c):
    """
    Crops image to the specified width and height at the specified positon.
    """
    width, height = img.size
    #print(pos_r,pos_c)
    left=0 if (pos_c-crop_width//2)<0 else pos_c-crop_width//2
    top=0 if (pos_r-crop_height//2)<0 else pos_r-crop_height//2    
    if (left+crop_width)>width:
        right=width
        left=width-crop_width
    else:
        right=left+crop_width
    if (top+crop_height)>height:
        bottom=height
        top=bottom-crop_height
    else:
        bottom=top+crop_height
    #print(left,top,right,bottom)
    
    # Crop the image
    cropped_img = img.crop((left, top, right, bottom))
    return cropped_img
       
parser=argparse.ArgumentParser()
parser.add_argument("-i","--input",help="Input file name.")
parser.add_argument("-c","--camera",help="Input from camera.")
parser.add_argument("-et","--edge_threshold",help="Threshold of edge detection.")
parser.add_argument("-b","--block_threshold",help="Block threshold.")
parser.add_argument("-p","--paint_threshold",help="Paint threshold.")
parser.add_argument("-s","--scale_factor",help="Scaling factor.")
parser.add_argument("-cw","--crop_width",help="Crop width.")
parser.add_argument("-cr","--crop_r",help="Crop position from top.")
parser.add_argument("-cc","--crop_c",help="Crop position from left.")
parser.add_argument("-or","--output_resolution",help="Output resolution.")
parser.add_argument("-j","--join_threshold",help="Sets join_threshold.")
args=parser.parse_args()


if args.edge_threshold:
    edge_threshold=int(args.edge_threshold)
else:
    edge_threshold=10
if args.block_threshold:
    block_threshold=int(args.block_threshold)
else:
    block_threshold=20
if args.paint_threshold:
    paint_threshold=int(args.paint_threshold)
else:
    paint_threshold=5
if args.scale_factor:
    scale_factor=int(args.scale_factor)
else:
    scale_factor=2
if args.crop_width:
    crop_width=int(args.crop_width)
else:
    crop_width=-1
if args.crop_r:
    crop_r=int(args.crop_r)
else:
    crop_r=1.5
if args.crop_c:
    crop_c=int(args.crop_c)
else:
    crop_c=1.5
if args.output_resolution:
    OUTPUT_RESOLUTION=int(args.output_resolution)
else:
    OUTPUT_RESOLUTION=600
if args.join_threshold:
    join_threshold=int(args.join_threshold)
else:
    join_threshold=10

            
def process_image(img_array_rgb_orig):
    global join_threshold
    start_time=time.time()
    img_array=np.array(Image.fromarray(img_array_rgb_orig).convert('L'))
    img_array_d=cuda.to_device(img_array)
    img_array_rgb_orig_d=cuda.to_device(img_array_rgb_orig)        
    
    edge1=Edge(img_array)
    edge1.find_edges(edge_threshold)
    edges1=edge1.get_edges_both()
    edges_input_d=cuda.to_device(edges1)

    threadsperblock=(16,16)
    blockspergrid=(math.ceil(img_array.shape[0]/16),math.ceil(img_array.shape[1]/16))
    #join_count=10
    n=1
    join_count=1
    while 1:
        out_image_d=cuda.to_device(edges_input_d.copy_to_host())
        join_edges[blockspergrid,threadsperblock](edges_input_d,out_image_d,join_count,100)
        cuda.synchronize()
        edges_input2_d=cuda.to_device(out_image_d.copy_to_host())    
        out_image2_d=cuda.to_device(edges_input2_d.copy_to_host())
        join_edges[blockspergrid,threadsperblock](edges_input2_d,out_image2_d,join_count,255)
        cuda.synchronize()
        edges_input_d=cuda.to_device(out_image2_d.copy_to_host())
        print("join count",n,"/",join_threshold,end='\r')
        if n>=join_threshold:
            print()
            break
        n+=1
        join_count+=1

    edges_joined=out_image2_d.copy_to_host()
    
    output_color=100
    edges_single=np.zeros(img_array.shape,dtype=np.uint8)
    edges_single_d=cuda.to_device(edges_single)
    clone_image[blockspergrid,threadsperblock](out_image2_d,edges_single_d,output_color)
    cuda.synchronize()
    edges_single_h=edges_single_d.copy_to_host()
    
    #edges_rgb_d=cuda.to_device(np.full(img_array_rgb_orig.shape,0,dtype=np.uint8))
    #clone_image_rgb[blockspergrid,threadsperblock](img_array_rgb_orig_d,out_image2_d,edges_rgb_d,255)
    #cuda.synchronize()
    #clone_image_rgb[blockspergrid,threadsperblock](img_array_rgb_orig_d,out_image2_d,edges_rgb_d,output_color)
    #cuda.synchronize()

    #edges_rgb_h=edges_rgb_d.copy_to_host()
    #edges_painted=paint_edges(edges_rgb_h,edges_joined,block_threshold,3)
    
    # Save the output to disk.
    #Image.fromarray(edges_painted).convert('RGB').save("edges_painted.png")
    Image.fromarray(edges_joined).convert('RGB').save("output_joined.png")
    Image.fromarray(edges_single_h).convert('RGB').save("output.png")
    Image.fromarray(edges1).convert('RGB').save("edges.png")
    Image.fromarray(img_array_rgb_orig).convert('RGB').save("frame.png")
    #print("Finished in",time.time()-start_time,"seconds at",float(1/(time.time()-start_time)),"fps.")  

def process_input():
    img_array_rgb=np.array(Image.open(args.input).convert('RGB'))
    global img_height
    global img_width
    global scale_factor
    global crop_r,crop_c
    img_height=img_array_rgb.shape[0]
    img_width=img_array_rgb.shape[1]
    if crop_r==1.5:
        crop_r=img_height//2
    if crop_c==1.5:
        crop_c=img_width//2    
    while 1:
        start_time=time.time()
        crop_width=OUTPUT_RESOLUTION//scale_factor
        if OUTPUT_RESOLUTION>img_width or OUTPUT_RESOLUTION>img_width or crop_width>img_width or crop_width>img_height:
            crop_width=-1
            crop_r=-1
            crop_c=-1
        print("crop_width=",crop_width)
        img_array_scaled=crop_and_scale_frame(img_array_rgb,scale_factor,crop_width,crop_r,crop_c)
        process_image(img_array_scaled)  
        print("Finished in",time.time()-start_time,"seconds at",float(1/(time.time()-start_time)),"fps.")
        
def crop_and_scale_frame(img_array_rgb_orig,scale_factor=1,crop_width=-1,crop_r=-1,crop_c=-1):
    #scale_factor=int(2048/max(img_array_rgb_orig.shape))
    print("scale=",scale_factor)
    if crop_width==-1:
        crop_width_=img_array_rgb_orig.shape[1]
        crop_height_=img_array_rgb_orig.shape[0]        
    else:
        crop_height_=crop_width
        crop_width_=crop_width
    if crop_r==-1:
        crop_r_=img_array_rgb_orig.shape[0]//2
    else:
        crop_r_=crop_r
    if crop_c==-1:
        crop_c_=img_array_rgb_orig.shape[1]//2
    else:
        crop_c_=crop_c
    #img_array_i=crop_center(Image.fromarray(img_array_rgb_orig).convert('L'),crop_width,crop_height)
    img_array_rgb_i=crop_center(Image.fromarray(img_array_rgb_orig),crop_width_,crop_height_,crop_r_,crop_c_)
    
    #img_array=np.array(img_array_i.resize((int(img_array_rgb_i.width*scale_factor),int(img_array_rgb_i.height*scale_factor)),Image.LANCZOS))
    img_array_rgb=np.array(img_array_rgb_i.resize((int(img_array_rgb_i.width*scale_factor),int(img_array_rgb_i.height*scale_factor)),Image.BICUBIC))
    return img_array_rgb

def process_camera_gst():
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    # Initialize GStreamer
    Gst.init(None)

    # GStreamer pipeline string for CSI camera
    csi_pipeline=" ! ".join([
        "nvarguscamerasrc sensor-id=0",  # Adjust sensor-id if multiple cameras
        "video/x-raw(memory:NVMM), width=(int)1920, height=(int)1080, format=(string)NV12, framerate=(fraction)30/1",
        "nvvidconv",
        "video/x-raw, format=(string)BGRx",
        "videoconvert",
        "video/x-raw, format=(string)RGB",
        "appsink name=sink emit-signals=true max-buffers=1 drop=true"
        ])
        
    # GStreamer pipeline string for USB camera    
    usb_pipeline=" ! ".join([
        "v4l2src device=/dev/video0 ! video/x-raw, width=1920,height=1080",
        "videoconvert",
        "video/x-raw, format=(string)RGB", # Add `videoflip method=rotate-180` to rotate camera.
        "appsink name=sink emit-signals=true max-buffers=1 drop=true"
        ])
        
    # Create pipeline
    pipeline = Gst.parse_launch(usb_pipeline) # Choose USB or CSI camera pipeline string as required
    appsink = pipeline.get_by_name("sink")

    # Start the pipeline
    pipeline.set_state(Gst.State.PLAYING)

    # Main loop
    while 1:
        start_time=time.time()
        sample = appsink.emit("try-pull-sample", 1000*Gst.MSECOND)
        if sample:
            buffer = sample.get_buffer()
            caps = sample.get_caps()
            width = caps.get_structure(0).get_value("width")
            height = caps.get_structure(0).get_value("height")
            
            # Map buffer to numpy array
            success, map_info = buffer.map(Gst.MapFlags.READ)
            if success:
                frame_data = np.frombuffer(map_info.data, dtype=np.uint8)
                frame = frame_data.reshape((height, width, 3))  # BGR format
                # Now `frame` is a NumPy array (height, width, 3)
                #print(f"Captured frame: {frame.shape}")
                buffer.unmap(map_info)            
                Image.fromarray(frame).convert('RGB').save("camera.png")
                global img_width
                global img_height
                global scale_factor
                global crop_r,crop_c
                img_width=width
                img_height=height
                if crop_r==1.5:
                    crop_r=img_height//2
                if crop_c==1.5:
                    crop_c=img_width//2
                crop_width=OUTPUT_RESOLUTION//scale_factor
                if OUTPUT_RESOLUTION>img_width or OUTPUT_RESOLUTION>img_width or crop_width>img_width or crop_width>img_height:
                    crop_width=-1
                    crop_r=-1
                    crop_c=-1
                print("crop_width=",crop_width)
                frame_scaled=crop_and_scale_frame(frame,scale_factor,crop_width,crop_r,crop_c)
                process_image(frame_scaled)                
            else:
                print("Buffer mapping failed.")
        print("Finished in",time.time()-start_time,"seconds at",float(1/(time.time()-start_time)),"fps.")    
    # Clean up
    pipeline.set_state(Gst.State.NULL)
    print("Pipeline stopped.")

img_width=-1
img_height=-1
crop_width=OUTPUT_RESOLUTION//scale_factor

def main():
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
        
    if args.camera:
        process_camera_gst()
    elif args.input:
        process_input()

def on_press(key):
    global scale_factor
    global crop_r,crop_c,crop_width
    global edge_threshold
    global img_width,img_height
    global join_threshold
    
    step=crop_width//15
    
    # `up arrow` key moves the crop position up.
    if key==keyboard.Key.up:
        if crop_r==-1:
            crop_r=img_height//2
        elif crop_r>0:
            crop_r-=step
            
    # `down arrow` key moves the crop position down.            
    if key==keyboard.Key.down:
        if crop_r==-1:
            crop_r=img_height//2
        elif crop_r<img_height:
            crop_r+=step
            
    # `left arrow` key moves the crop position left.            
    if key==keyboard.Key.left:
        if crop_c==-1:
            crop_c=img_width//2
        elif crop_c>0:
            crop_c-=step
            
    # `right arrow` key moves the crop position right.            
    if key==keyboard.Key.right:
        if crop_c==-1:
            crop_c=img_width//2
        elif crop_c<img_width:
            crop_c+=step  
            
    # `+` Plus key zooms in the crop
    if key==keyboard.KeyCode.from_char('+'):
        if scale_factor<1:
            scale_factor+=0.1
        elif 1<=scale_factor<12:
            scale_factor+=0.5
            
    # `-` Minus key zooms out the crop            
    if key==keyboard.KeyCode.from_char('-'):
        if scale_factor>1:
            scale_factor-=0.5
        elif scale_factor>0.15 and scale_factor<=1:
            scale_factor-=0.1
            
    # `t` Lowercase t increases `edge_threshold`
    if key==keyboard.KeyCode.from_char('t'):
        if edge_threshold<100:
            edge_threshold+=5
    
    # `T` Uppercase T decreases `edge_threshold`
    if key==keyboard.KeyCode.from_char('T'):
        if edge_threshold>5:
            edge_threshold-=5
    
     # `j` lowercase j increases `join_threshold`
    if key==keyboard.KeyCode.from_char('j'):
        if join_threshold<100:
            join_threshold+=5
            
     # `J` Uppercase J decreases `join_threshold`
    if key==keyboard.KeyCode.from_char('J'):
        if join_threshold>5:
            join_threshold-=5
    print("crop_r",crop_r,"crop_c",crop_c,"scale_factor",scale_factor,"edge_threshold",edge_threshold,"join_threshold",join_threshold)
                
if __name__ == '__main__':
    main()
