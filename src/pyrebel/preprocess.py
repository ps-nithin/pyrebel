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

from numba import cuda,float64,int32,int64
import math
import numpy as np
from math import sqrt
import os
os.environ['NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS']="0"
from pyrebel.getnonzeros import * 

TPB=128

@cuda.jit
def fence_image(img_array,img_fenced_d):
    """Sets the limits of the image."""
    
    r,c=cuda.grid(2)
    if r>=0 and r<img_array.shape[0] and c>=0 and c<img_array.shape[1]:
        if r==0 or c==0 or r==img_array.shape[0]-1 or c==img_array.shape[1]-1:
            img_fenced_d[r][c]=500

@cuda.jit
def scale_img_cuda(img,img_scaled):
    """Scales the input image three times. This ensures that closed boundary is obtained for lone pixels / blobs that are single pixel wide."""

    r,c=cuda.grid(2)
    if r<img.shape[0] and c<img.shape[1]:
        img_scaled[r*3][c*3]=img[r][c]
        img_scaled[r*3][c*3+1]=img[r][c]
        img_scaled[r*3][c*3+2]=img[r][c]
        img_scaled[r*3+1][c*3]=img[r][c]
        img_scaled[r*3+1][c*3+1]=img[r][c]
        img_scaled[r*3+1][c*3+2]=img[r][c]
        img_scaled[r*3+2][c*3]=img[r][c]
        img_scaled[r*3+2][c*3+1]=img[r][c]
        img_scaled[r*3+2][c*3+2]=img[r][c]

@cuda.jit
def read_bound_cuda(img,img_boundary_d):
    """Filters pixels which belong to a boundary."""
    
    r,c=cuda.grid(2)
    threshold=0
    if r>0 and r<img.shape[0]-1 and c>0 and c<img.shape[1]-1:
        if abs(img[r][c]-img[r][c+1])>threshold: # left ro right
            img_boundary_d[r][c]=img[r][c]
            img_boundary_d[r][c+1]=img[r][c+1]
        
        if abs(img[r][c]-img[r+1][c])>threshold: # top to bottom
            img_boundary_d[r][c]=img[r][c]
            img_boundary_d[r+1][c]=img[r+1][c]
        
        if abs(img[r][c]-img[r+1][c+1])>threshold: # diagonal
            img_boundary_d[r][c]=img[r][c]
            img_boundary_d[r+1][c+1]=img[r+1][c+1]

        if abs(img[r+1][c]-img[r][c+1])>threshold: # diagonal
            img_boundary_d[r+1][c]=img[r+1][c]
            img_boundary_d[r][c+1]=img[r][c+1]    

@cuda.jit
def get_bound_cuda2(tmp_img,bound_len_low,bound_len_high,seed_map_d,bound_info):
    """Finds the seed pixel (the top-left pixel / pixel with lowest index in a boundary / blob) for each boundary / blob in the image."""
    
    ri,ci=cuda.grid(2)
    r=ri*3
    c=ci*3
    # last=0,1,2,3 for n,e,s,w respectively
    if r>0 and r<tmp_img.shape[0]-1 and r%3==0 and c>0 and c<tmp_img.shape[1]-1 and c%3==0 and tmp_img[r][c]!=500 and tmp_img[r][c-1]!=tmp_img[r][c+1] and tmp_img[r-1][c]!=tmp_img[r+1][c]:
        y=r
        x=c
        color=tmp_img[r][c]
        n=1
        cur_i=r*tmp_img.shape[1]+c
        min_i=cur_i
        last=-1
        if tmp_img[r-1][c]==color:
            r-=1
            last=2
        elif tmp_img[r][c+1]==color:
            c+=1
            last=3
        elif tmp_img[r+1][c]==color:
            r+=1
            last=0
        elif tmp_img[r][c-1]==color:
            c-=1
            last=1
        while 1:
            if r==y and c==x:
                break
            n+=1
            cur_i=r*tmp_img.shape[1]+c
            if cur_i<min_i:
                min_i=cur_i
            if tmp_img[r-1][c]==color and last!=0:
                r-=1
                last=2
            elif tmp_img[r][c+1]==color and last!=1:
                c+=1
                last=3
            elif tmp_img[r+1][c]==color and last!=2:
                r+=1
                last=0
            elif tmp_img[r][c-1]==color and last!=3:
                c-=1
                last=1
        cuda.syncthreads()
        if n>bound_len_low and n<bound_len_high:
            bound_info[min_i][0]=min_i
            bound_info[min_i][1]=n
        seed_map_d[cur_i]=min_i
        #cuda.atomic.max(bound_max_d[min_i],0,d_tmp_max)

@cuda.jit
def get_bound_data_init(nz_a,nz_s_cum,tmp_img,bound_data_d,bound_mark_init_d):
    """Finds the pixels of each boundary / blob in the image in order, starting from the seed pixel."""
    
    ci=cuda.grid(1)
    if ci<nz_a.shape[0]:
        index=nz_a[ci]
        y=int(index/tmp_img.shape[1])
        x=index%tmp_img.shape[1]
        r=y
        c=x
        color=tmp_img[r][c]
        n=nz_s_cum[ci]
        bound_data_d[n]=r*tmp_img.shape[1]+c
        bound_mark_init_d[n]=ci
        last=-1
        if tmp_img[r-1][c]==color:
            r-=1
            last=2
        elif tmp_img[r][c+1]==color:
            c+=1
            last=3
        elif tmp_img[r+1][c]==color:
            r+=1
            last=0
        elif tmp_img[r][c-1]==color:
            c-=1
            last=1
        while 1:
            if r==y and c==x:
                break
            n+=1
            bound_data_d[n]=r*tmp_img.shape[1]+c
            bound_mark_init_d[n]=ci
            if tmp_img[r-1][c]==color and last!=0:
                r-=1
                last=2
            elif tmp_img[r][c+1]==color and last!=1:
                c+=1
                last=3
            elif tmp_img[r+1][c]==color and last!=2:
                r+=1
                last=0
            elif tmp_img[r][c-1]==color and last!=3:
                c-=1
                last=1

@cuda.jit
def get_dist_data_init_block(nz_s_d,nz_s_cum_d,bound_data_d,bound_mark_init_d,shape_d,dist_data_d):
    """Finds the maximum distance of each pixel in the boundary to any other pixel in the boundary.
    This is an improved version of get_dist_data_init() using block reduction."""
    
    ci=cuda.blockIdx.x
    tid=cuda.threadIdx.x

    # Shared memory for reduction
    shared_dist=cuda.shared.array(TPB,dtype=int64)
    shared_idx=cuda.shared.array(TPB,dtype=int32)

    if ci>=len(bound_data_d):
        return

    # Segment information
    mark=bound_mark_init_d[ci]

    start=nz_s_cum_d[mark]
    count=nz_s_d[mark]

    # Reference point
    index=bound_data_d[ci]

    width=shape_d[1]

    y=index//width
    x=index%width

    # -----------------------------------------
    # 1. Parallel distance calculation
    # -----------------------------------------

    max_dist=int64(-1.0)
    max_idx=int32(-1)

    i=tid

    while i<count:
        index2=bound_data_d[start+i]
        r=index2//width
        c=index2%width
        
        dy=int64(r)-int64(y)
        dx=int64(c)-int64(x)

        # Squared Euclidean distance
        d= dy*dy+dx*dx

        if d>max_dist:
            max_dist=d
            max_idx=index2
        elif d==max_dist and index2<max_idx:
            max_idx=index2

        i+=TPB

    # Store thread-local maximum
    shared_dist[tid]=max_dist
    shared_idx[tid]=max_idx

    cuda.syncthreads()

    # -----------------------------------------
    # 2. Shared-memory block reduction
    # -----------------------------------------

    stride=TPB//2

    while stride>0:
        if tid<stride:
            d1=shared_dist[tid]
            d2=shared_dist[tid+stride]
            if d2>d1:
                shared_dist[tid]=d2
                shared_idx[tid]=shared_idx[tid+stride]
            elif d1==d2:
                idx1=shared_idx[tid]
                idx2=shared_idx[tid+stride]

                # Deterministic tie-breaking
                if idx1==-1 or (idx2!=-1 and idx2<idx1):
                    shared_idx[tid]=idx2

        cuda.syncthreads()
        stride//=2

    # -----------------------------------------
    # 3. Write final result
    # -----------------------------------------

    if tid==0:
        dist_data_d[ci, 0]=math.sqrt(float(shared_dist[0]))
        dist_data_d[ci, 1]=shared_idx[0]

@cuda.jit
def get_dist_data_init(bound_data_d,tmp_img,dist_data_d):
    """Finds the maximum distance of each pixel in the boundary to any other pixel in the boundary."""
    
    ci=cuda.grid(1)
    if ci<len(bound_data_d):
        index=bound_data_d[ci]
        y=int(index/tmp_img.shape[1])
        x=index%tmp_img.shape[1]
        r=y
        c=x
        max_r=y
        max_c=x
        d_max=0.0
        color=tmp_img[r][c]
        last=-1
        if tmp_img[r-1][c]==color:
            r-=1
            last=2
        elif tmp_img[r][c+1]==color:
            c+=1
            last=3
        elif tmp_img[r+1][c]==color:
            r+=1
            last=0
        elif tmp_img[r][c-1]==color:
            c-=1
            last=1
        while 1:
            if r==y and c==x:
                break
            d_cur=sqrt(float(pow(r-y,2)+pow(c-x,2)))
            if d_cur>d_max:
                d_max=d_cur
                max_r=r
                max_c=c
            if tmp_img[r-1][c]==color and last!=0:
                r-=1
                last=2
            elif tmp_img[r][c+1]==color and last!=1:
                c+=1
                last=3
            elif tmp_img[r+1][c]==color and last!=2:
                r+=1
                last=0
            elif tmp_img[r][c-1]==color and last!=3:
                c-=1
                last=1
        dist_data_d[ci][0]=d_max
        dist_data_d[ci][1]=max_r*tmp_img.shape[1]+max_c

@cuda.jit
def get_max_dist(nz_s_cum_d,nz_s_d,bound_data_d,dist_data_d,max_dist_d,max_dist_val_d):
    """Finds a pair of pixels which are farthest to each other in a boundary."""
    
    ci=cuda.grid(1)
    if ci<len(nz_s_d):
        n=nz_s_cum_d[ci]
        s=0
        d_max=dist_data_d[n][0]
        d_max_i=n
        while 1:
            s+=1
            if dist_data_d[n][0]>d_max:
                d_max=dist_data_d[n][0]
                d_max_i=n
            if s==nz_s_d[ci]:
                break
            n+=1
        max_dist_val_d[ci]=d_max
        max_dist_d[ci][0]=bound_data_d[d_max_i]
        max_dist_d[ci][1]=int(dist_data_d[d_max_i][1])
   
@cuda.jit
def get_bound_data_order(nz_a_max_dist,nz_si_cum_d,tmp_img,init_bound_abstract,bound_data_order_d,bound_threshold_d,bound_mark_d,ba_size_d,threshold_in,boundbox_d):
    """
    1. Finds the pixels of each boundary / blob in the image in order, starting from the pair of farthest pixels.
    2. Finds the initial abstract pixels.
    3. Maps each pixels to its boundary / blob.
    """    

    ci=cuda.grid(1)
    if ci<len(nz_a_max_dist):
        index=nz_a_max_dist[ci][0]
        index2=nz_a_max_dist[ci][1]
        y=int(index/tmp_img.shape[1])
        x=index%tmp_img.shape[1]
        y2=int(index2/tmp_img.shape[1])
        x2=index2%tmp_img.shape[1]
        threshold_ratio=threshold_in
        threshold=sqrt(float(pow(y2-y,2)+pow(x2-x,2)))/threshold_ratio
        if threshold<5:
            threshold=5
        r=y
        c=x
        color=tmp_img[r][c]
        n=nz_si_cum_d[ci]
        init_n=ci
        init_bound_abstract[n]=n+1
        bound_threshold_d[n]=threshold
        bound_mark_d[n]=init_n
        cuda.atomic.add(ba_size_d,init_n,1)
        bound_data_order_d[n]=r*tmp_img.shape[1]+c
        max_r=y
        min_r=y
        max_c=c
        min_c=c
        last=-1
        if tmp_img[r-1][c]==color:
            r-=1
            last=2
        elif tmp_img[r][c+1]==color:
            c+=1
            last=3
        elif tmp_img[r+1][c]==color:
            r+=1
            last=0
        elif tmp_img[r][c-1]==color:
            c-=1
            last=1
        while 1:
            if r==y and c==x:
                bound_data_order_d[n+1]=y*tmp_img.shape[1]+x
                init_bound_abstract[n+1]=n+2
                bound_threshold_d[n+1]=threshold
                bound_mark_d[n+1]=init_n
                cuda.atomic.add(ba_size_d,init_n,1)
                break
            n+=1
            bound_data_order_d[n]=r*tmp_img.shape[1]+c
            bound_threshold_d[n]=threshold
            bound_mark_d[n]=init_n
            if r>max_r:
                max_r=r
            if r<min_r:
                min_r=r
            if c>max_c:
                max_c=c
            if c<min_c:
                min_c=c
            if y2==r and x2==c:
                init_bound_abstract[n]=n+1
                cuda.atomic.add(ba_size_d,init_n,1)
                
            if tmp_img[r-1][c]==color and last!=0:
                r-=1
                last=2
            elif tmp_img[r][c+1]==color and last!=1:
                c+=1
                last=3
            elif tmp_img[r+1][c]==color and last!=2:
                r+=1
                last=0
            elif tmp_img[r][c-1]==color and last!=3:
                c-=1
                last=1
        boundbox_d[ci][0]=min_c
        boundbox_d[ci][1]=min_r
        boundbox_d[ci][2]=max_c
        boundbox_d[ci][3]=max_r
        
@cuda.jit
def increment_by_one(array_d):
    """Increments each item the array by one."""
    
    ci=cuda.grid(1)
    if ci<len(array_d):
        array_d[ci]+=1
        cuda.syncthreads()


@cuda.jit
def decrement_by_one(array_d):
    """Decrements each item in the array by one."""
    
    ci=cuda.grid(1)
    if ci<len(array_d):
        array_d[ci]-=1
        cuda.syncthreads()
                     
class Preprocess:
    def __init__(self,img_array):
        self.img_array=img_array
        self.bound_len_low=64
        self.bound_len_high=img_array.shape[0]*img_array.shape[1]*9
        self.nz_s=[]
        self.nz_a=[]
        self.bound_data_ordered_h=[]
        self.bound_abstract_h=[]
        self.img_scaled_h=[]
        self.bound_mark_h=[]
        self.boundbox_h=[]
        
    def preprocess_image(self):
        img_array_d=cuda.to_device(self.img_array)
        threadsperblock=(16,16)
        blockspergrid_x=math.ceil(self.img_array.shape[0]/threadsperblock[0])
        blockspergrid_y=math.ceil(self.img_array.shape[1]/threadsperblock[1])
        blockspergrid=(blockspergrid_x,blockspergrid_y)
        img_fenced_d=img_array_d
        fence_image[blockspergrid,threadsperblock](img_array_d,img_fenced_d)
        cuda.synchronize()
        scaled_shape=np.array([self.img_array.shape[0]*3,self.img_array.shape[1]*3])
        scaled_shape_d=cuda.to_device(scaled_shape)
        img_scaled_d=cuda.device_array(scaled_shape,dtype=np.int32)
        scale_img_cuda[blockspergrid,threadsperblock](img_fenced_d,img_scaled_d)
        cuda.synchronize()
        self.img_scaled_h=img_scaled_d.copy_to_host()
        
        threadsperblock=(16,16)
        blockspergrid_x=math.ceil(scaled_shape[0]/threadsperblock[0])
        blockspergrid_y=math.ceil(scaled_shape[1]/threadsperblock[1])
        blockspergrid=(blockspergrid_x,blockspergrid_y)
        img_boundary=np.full(scaled_shape,500,dtype=np.int32)
        img_boundary_d=cuda.to_device(img_boundary)
        read_bound_cuda[blockspergrid,threadsperblock](img_scaled_d,img_boundary_d)
        cuda.synchronize()
        bound_info=np.zeros([scaled_shape[0]*scaled_shape[1],2],dtype=np.int32)
        bound_info_d=cuda.to_device(bound_info)
        seed_map=np.zeros(scaled_shape[0]*scaled_shape[1],dtype=np.int32)
        seed_map_d=cuda.to_device(seed_map)
        threadsperblock=(16,16)
        blockspergrid_x=math.ceil(self.img_array.shape[0]/threadsperblock[0])
        blockspergrid_y=math.ceil(self.img_array.shape[1]/threadsperblock[1])
        blockspergrid=(blockspergrid_x,blockspergrid_y)
        get_bound_cuda2[blockspergrid,threadsperblock](img_boundary_d,self.bound_len_low,self.bound_len_high,seed_map_d,bound_info_d)
        cuda.synchronize()
        
        binfo=bound_info_d.copy_to_host()
        a=binfo.transpose()[0]
        s=binfo.transpose()[1]
        #self.nz_a=get_non_zeros(a)
        self.nz_a=a[a!=0]
        #self.nz_s=get_non_zeros(s)
        self.nz_s=s[s!=0]
        
        nz_s_cum_=np.cumsum(self.nz_s)
        nz_s_cum=np.delete(np.insert(nz_s_cum_,0,0),-1)
        nz_s_cum_d=cuda.to_device(nz_s_cum)
        nz_a_d=cuda.to_device(self.nz_a)
        nz_s_d=cuda.to_device(self.nz_s)
    
        nz_si_d=cuda.to_device(self.nz_s)
        increment_by_one[len(self.nz_s),1](nz_si_d)
        nz_si=nz_si_d.copy_to_host()
        nz_si_cum_=np.cumsum(nz_si)
        nz_si_cum=np.delete(np.insert(nz_si_cum_,0,0),-1)
        nz_si_cum_d=cuda.to_device(nz_si_cum)

        bound_data_d=cuda.device_array([nz_s_cum_[-1]],dtype=np.int32)
        bound_mark_init_d=cuda.device_array([nz_s_cum_[-1]],dtype=np.int32)
        get_bound_data_init[math.ceil(len(self.nz_a)/256),256](nz_a_d,nz_s_cum_d,img_boundary_d,bound_data_d,bound_mark_init_d)
        cuda.synchronize()

        dist_data_d=cuda.device_array([nz_s_cum_[-1],2],dtype=np.float64)
        blocks_per_grid = len(bound_data_d)
        get_dist_data_init_block[blocks_per_grid,TPB](nz_s_d,nz_s_cum_d,bound_data_d,bound_mark_init_d,scaled_shape_d,dist_data_d)
        cuda.synchronize()

        max_dist_val_d=cuda.to_device(np.zeros(len(self.nz_s),dtype=np.float64))      
        max_dist_d=cuda.device_array([len(self.nz_s),2],dtype=np.int32)
        get_max_dist[math.ceil(len(self.nz_s)/1),1](nz_s_cum_d,nz_s_d,bound_data_d,dist_data_d,max_dist_d,max_dist_val_d)
        cuda.synchronize()

        bound_data_ordered_d=cuda.device_array([nz_si_cum_[-1]],dtype=np.int32)
        bound_abstract=np.zeros([nz_si_cum_[-1]],dtype=np.int32)
        bound_abstract_d=cuda.to_device(bound_abstract)
        bound_threshold=np.zeros([nz_si_cum_[-1]],dtype=np.float64)
        bound_mark_d=cuda.device_array([nz_si_cum_[-1]],dtype=np.int32)
        bound_threshold_d=cuda.to_device(bound_threshold)
        ba_size=np.zeros([nz_si_cum_[-1]],dtype=np.int32)
        ba_size_d=cuda.to_device(ba_size)
        boundbox_d=cuda.to_device(np.zeros([len(self.nz_a),4],dtype=np.int32))
        get_bound_data_order[math.ceil(len(self.nz_a)/256),256](max_dist_d,nz_si_cum_d,img_boundary_d,bound_abstract_d,bound_data_ordered_d,bound_threshold_d,bound_mark_d,ba_size_d,5,boundbox_d)
        cuda.synchronize()
        self.bound_data_ordered_h=bound_data_ordered_d.copy_to_host()
        self.bound_abstract_h=bound_abstract_d.copy_to_host()
        self.bound_mark_h=bound_mark_d.copy_to_host()    
        self.max_dist_val_h=max_dist_val_d.copy_to_host()
        self.boundbox_h=boundbox_d.copy_to_host()
        
    def set_bound_size(self,min_size=False,max_size=False):
        """Sets the minimum and maximum threshold of boundary size."""
        if min_size:
            self.bound_len_low=min_size
        if max_size:
            self.bound_len_high=max_size
    
    def get_bound_size(self):
        """Returns the size of each boundary."""
        return self.nz_s
    
    def get_max_dist(self):
        """Returns the diagonal distance of each boundary."""
        return self.max_dist_val_h
        
    def get_bound_seed(self):
        """Returns the seed pixel of each boundary."""
        return self.nz_a
        
    def get_image_scaled(self):
        """Returns the scaled image of the input image."""
        return self.img_scaled_h
        
    def get_bound_data(self):
        """Returns the pixels of each boundary in the image."""
        return self.bound_data_ordered_h
    
    def get_bound_mark(self):
        """Returns pixel-blob mapping."""
        return self.bound_mark_h
    
    def get_init_abstract(self):
        """Returns initial abstract pixels."""
        return self.bound_abstract_h

    def get_boundbox(self):
        """Returns bounding box."""
        return self.boundbox_h
