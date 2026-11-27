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

from pyrebel.getnonzeros import *
import numpy as np
from numba import cuda,int64
import cmath,math
from math import sqrt

TPB = 128

@cuda.jit
def find_ba_max_pd_block(nz_ba_d,nz_ba_size_d,bound_data_ordered_d,ba_max_pd_d,scaled_shape):
    """Finds the maximum perpendicular distance for each abstract segment using block reduction.
    This is an improved version of "find_ba_max_pd()"."""
    
    ci=cuda.blockIdx.x
    tid=cuda.threadIdx.x
    n_segments=len(nz_ba_d)-1
    
    if ci>=n_segments:
        return

    start=nz_ba_d[ci]
    end=nz_ba_d[ci+1]

    # Preserve the original behavior for short segments.
    if end<=start+1:
        return

    width=scaled_shape[1]

    # Load endpoints.
    a=bound_data_ordered_d[start-1]
    b=bound_data_ordered_d[end-1]
    a0=a//width
    a1=a%width
    b0=b//width
    b1=b%width
    dx=a1-b1
    dy=a0-b0

    # Shared memory for block reduction.
    shared_max=cuda.shared.array(TPB,dtype=int64)
    shared_idx=cuda.shared.array(TPB,dtype=int64)

    # Each thread calculates its local maximum.
    local_max=-1
    local_idx=9223372036854775807

    n=start+tid
    while n<end:
        c=bound_data_ordered_d[n-1]
        c0=c//width
        c1=c%width
        numerator=abs(dx*(a0-c0)-dy*(a1-c1))

        # Maximum numerator, breaking ties by smallest index.
        if (numerator>local_max or (numerator==local_max and n<local_idx)):
            local_max=numerator
            local_idx=n
        n+=TPB
        
    # Write local maxima to shared memory.
    shared_max[tid]=local_max
    shared_idx[tid]=local_idx

    cuda.syncthreads()

    # Parallel reduction.
    offset=TPB//2
    while offset>0:

        if tid<offset:
            other_max=shared_max[tid+offset]
            other_idx=shared_idx[tid+offset]
            current_max=shared_max[tid]
            current_idx=shared_idx[tid]
            if (other_max>current_max or (other_max==current_max and other_idx<current_idx)):
                shared_max[tid]=other_max
                shared_idx[tid]=other_idx
        cuda.syncthreads()

        offset//=2

    # Thread zero writes the final result.
    if tid==0:
        max_num=shared_max[0]
        max_idx=shared_idx[0]
        denominator=math.sqrt(float(dx*dx+dy*dy))
        ba_max_pd_d[ci,0]=(float(max_num)/denominator)
        ba_max_pd_d[ci,1]=max_idx

@cuda.jit
def find_ba_max_pd(nz_ba_d,nz_ba_size_d,bound_data_ordered_d,ba_max_pd_d,scaled_shape):
    """Finds the maximum perpendicular distance for each abstract segment."""
    
    ci=cuda.grid(1)
    if ci<len(nz_ba_d)-1:
        if nz_ba_d[ci]+1==nz_ba_d[ci+1]:
            return
        a=bound_data_ordered_d[nz_ba_d[ci]-1]
        b=bound_data_ordered_d[nz_ba_d[ci+1]-1]
        a0=int(a/scaled_shape[1])
        a1=a%scaled_shape[1]
        b0=int(b/scaled_shape[1])
        b1=b%scaled_shape[1]
        #threshold=bound_threshold_d[nz_ba_d[ci]]
        #threshold=cmath.sqrt(float(pow(b0-a0,2)+pow(b1-a1,2))).real/8
        dx=a1-b1
        dy=a0-b0
        denominator=math.sqrt(dx*dx+dy*dy)
        n=nz_ba_d[ci]
        i=0
        pd_max=0.0
        pd_max_i=n
        while 1:
            if n==nz_ba_d[ci+1]:
                break
            c=bound_data_ordered_d[n-1]
            c0=int(c/scaled_shape[1])
            c1=c%scaled_shape[1]
            #pd=abs((a1-b1)*(a0-c0)-(a0-b0)*(a1-c1))/cmath.sqrt(pow(a1-b1,2)+pow(a0-b0,2)).real
            pd = abs(dx*(a0-c0)-dy*(a1-c1))/denominator
            if pd>pd_max:
                pd_max=pd
                pd_max_i=n
            n+=1
        ba_max_pd_d[ci][0]=pd_max
        ba_max_pd_d[ci][1]=pd_max_i
        """
        if pd_max>threshold:
            bound_abstract_d[pd_max_i]=pd_max_i
            seed_=bound_mark_d[nz_ba_d[ci]-1]
            #ba_size_d[seed_]+=1
            cuda.atomic.add(ba_size_d,seed_,1)
        """

@cuda.jit
def find_next_ba(ba_max_pd_d,nz_ba_size_d,nz_ba_size_cum_d,bound_abstract_d,threshold_d,pd):
    """Finds one abstract pixel per boundary / blob."""
    
    ci=cuda.grid(1)
    if ci<len(nz_ba_size_d):
        n=nz_ba_size_cum_d[ci]
        s=1
        d_max=0.0
        d_max_i=n
        while 1:
            if ba_max_pd_d[n][0]>d_max:
                d_max=ba_max_pd_d[n][0]
                d_max_i=int(ba_max_pd_d[n][1])
            if s==nz_ba_size_d[ci]-1:
                break
            s+=1
            n+=1
        #cuda.syncthreads()
        if d_max>threshold_d[ci]:
            bound_abstract_d[d_max_i-1]=d_max_i
            nz_ba_size_d[ci]+=1
            pd[0]=d_max

@cuda.jit
def find_next_ba_all(ba_max_pd_d,nz_ba_size_d,nz_ba_size_cum_d,bound_abstract_d,threshold_d):
    """Finds one abstract pixel for each abstract segment in a boundary / blob."""
    
    ci=cuda.grid(1)
    if ci<len(nz_ba_size_d):
        n=nz_ba_size_cum_d[ci]
        s=1
        ba_added=0
        #d_max=0.0
        #d_max_i=n
        while 1:
            if ba_max_pd_d[n][0]>threshold_d[ci]:
                #d_max=ba_max_pd_d[n][0]
                d_max_i=int(ba_max_pd_d[n][1])
                bound_abstract_d[d_max_i-1]=d_max_i
                ba_added+=1
            if s==nz_ba_size_d[ci]-1:
                break
            s+=1
            n+=1
        #cuda.syncthreads()
        #cuda.atomic.add(nz_ba_size_d,ci,ba_added)
        nz_ba_size_d[ci]+=ba_added
        #if d_max>ba_threshold:
        #    bound_abstract_d[d_max_i]=d_max_i
        #    nz_ba_size_d[ci]+=1

@cuda.jit
def find_change(nz_ba_size_d,nz_ba_size_cum_d,nz_ba_d,bound_data_ordered_d,scaled_shape,max_dist_d,ba_change_d,ba_sign_d,ba_dist_d):
    """Finds signatures for the current layer of abstraction."""
    
    ci=cuda.grid(1)
    if ci<len(nz_ba_size_d):
        n=nz_ba_size_cum_d[ci]
        s=nz_ba_size_d[ci]-2
        a=bound_data_ordered_d[nz_ba_d[n+s]-1]
        b=bound_data_ordered_d[nz_ba_d[n]-1]
        c=bound_data_ordered_d[nz_ba_d[n+1]-1]
        a0=int(a/scaled_shape[1])
        a1=a%scaled_shape[1]
        b0=int(b/scaled_shape[1])
        b1=b%scaled_shape[1]
        c0=int(c/scaled_shape[1])
        c1=c%scaled_shape[1]
            
        angle_pre=math.atan2(a1-b1,a0-b0)*180/math.pi
        angle_cur=math.atan2(b1-c1,b0-c0)*180/math.pi
        diff=angle_diff(angle_pre,angle_cur)
        ba_change_d[n]=diff
        if diff<0:
            ba_sign_d[n]=-1
        elif diff>0:
            ba_sign_d[n]=1
        dx=b0-c0
        dy=b1-c1        
        #ba_dist_d[n]=sqrt(float(pow(b0-c0,2)+pow(b1-c1,2)))/max_dist_d[ci]
        ba_dist_d[n]=math.sqrt(dx*dx+dy*dy)/max_dist_d[ci]
        n=nz_ba_size_cum_d[ci]+1
        s=0
        while 1:
            if s==nz_ba_size_d[ci]-2:
                break
            a=bound_data_ordered_d[nz_ba_d[n+s-1]-1]
            b=bound_data_ordered_d[nz_ba_d[n+s]-1]
            c=bound_data_ordered_d[nz_ba_d[n+s+1]-1]
            a0=int(a/scaled_shape[1])
            a1=a%scaled_shape[1]
            b0=int(b/scaled_shape[1])
            b1=b%scaled_shape[1]
            c0=int(c/scaled_shape[1])
            c1=c%scaled_shape[1]
            
            angle_pre=math.atan2(a1-b1,a0-b0)*180/math.pi
            angle_cur=math.atan2(b1-c1,b0-c0)*180/math.pi
            diff=angle_diff(angle_pre,angle_cur)
            ba_change_d[n+s]=diff
            if diff<0:
                ba_sign_d[n+s]=-1
            elif diff>0:
                ba_sign_d[n+s]=1
            dx=b0-c0
            dy=b1-c1
            #ba_dist_d[n+s]=sqrt(float(pow(b0-c0,2)+pow(b1-c1,2)))/max_dist_d[ci]
            ba_dist_d[n+s]=math.sqrt(dx*dx+dy*dy)/max_dist_d[ci]
            s+=1

@cuda.jit(device=True)
def angle_diff(a,b):
    """Finds the change in direction between angles 'a' and 'b'."""
    
    diff=b-a
    if diff>180:
        diff=diff-360
    elif diff<-180:
        diff=diff+360
    return diff


class Abstract:
    def __init__(self,bound_data_ordered_h,n_bounds,bound_abstract_h,shape_h,is_closed,max_dist_h,threshold_resolution=-1):
        # Inputs
        self.bound_data_ordered_d=cuda.to_device(bound_data_ordered_h)
        self.n_bounds=n_bounds
        self.init_bound_abstract_h=bound_abstract_h
        self.bound_abstract_h=bound_abstract_h
        self.threshold_resolution=threshold_resolution
        self.shape_h=shape_h
        self.is_closed=is_closed
        self.pd=np.full(1,np.inf,dtype=np.float32)
        self.pd_change=0
        self.max_dist_h=max_dist_h
        self.max_dist_d=cuda.to_device(max_dist_h)
        if is_closed:
            self.ba_size=np.full(n_bounds,3,dtype=np.int32)
            self.layer_count=3
        else:
            self.ba_size=np.full(n_bounds,2,dtype=np.int32)
            self.layer_count=2
 
        #self.nz_ba=get_non_zeros(bound_abstract_h)
        self.nz_ba=bound_abstract_h[bound_abstract_h!=0]
        self.ba_sign_h=np.zeros([len(self.nz_ba)],dtype=np.int32)
        
    def do_abstract_all(self,ba_threshold=-1):
        """Finds all layers of abstraction."""
        
        if ba_threshold==-1:
            if self.threshold_resolution==-1:
                print("Invalid threshold.")
                return
            else:
                threshold_d=cuda.to_device(self.max_dist_h*self.threshold_resolution)
        else:
            threshold_d=cuda.to_device(np.full(self.n_bounds,ba_threshold,dtype=np.float64))
            
        bound_abstract_d=cuda.to_device(self.bound_abstract_h)
        shape_d=cuda.to_device(self.shape_h)
        #nz_ba=get_non_zeros(self.bound_abstract_h)
        nz_ba=self.bound_abstract_h[self.bound_abstract_h!=0]
        nz_ba_d=cuda.to_device(nz_ba)

            
        ba_size_d=cuda.to_device(self.ba_size)
        ba_size_cum_=np.cumsum(self.ba_size)
        ba_size_cum=np.delete(np.insert(ba_size_cum_,0,0),-1)
        ba_size_cum_d=cuda.to_device(ba_size_cum)
        
        ba_max_pd=np.zeros([len(nz_ba),2],np.float64)
        ba_max_pd_d=cuda.to_device(ba_max_pd)
        ba_size_cum_old=ba_size_cum_[-1]

        while 1:            
            #find_ba_max_pd[math.ceil(len(nz_ba)/32),32](nz_ba_d,ba_size_d,self.bound_data_ordered_d,ba_max_pd_d,shape_d)
            n_segments=len(nz_ba_d)-1
            find_ba_max_pd_block[n_segments,TPB](nz_ba_d,ba_size_d,self.bound_data_ordered_d,ba_max_pd_d,shape_d)            
            cuda.synchronize()
            find_next_ba_all[math.ceil(len(self.ba_size)/32),32](ba_max_pd_d,ba_size_d,ba_size_cum_d,bound_abstract_d,threshold_d)
            #cuda.synchronize()


            bound_abstract_h=bound_abstract_d.copy_to_host()
            #nz_ba=get_non_zeros(bound_abstract_h)
            nz_ba=bound_abstract_h[bound_abstract_h!=0]
            nz_ba_d=cuda.to_device(nz_ba)
        
            ba_max_pd=np.zeros([len(nz_ba),2],np.float64)
            ba_max_pd_d=cuda.to_device(ba_max_pd)

            ba_size=ba_size_d.copy_to_host()
            ba_size_cum_=np.cumsum(ba_size)
            ba_size_cum=np.delete(np.insert(ba_size_cum_,0,0),-1)
            ba_size_cum_d=cuda.to_device(ba_size_cum)
            
            if ba_size_cum_[-1]==ba_size_cum_old:
                ba_change=np.zeros([len(nz_ba)],dtype=np.float64)
                ba_change_d=cuda.to_device(ba_change)
                ba_sign=np.zeros([len(nz_ba)],dtype=np.int32)
                ba_sign_d=cuda.to_device(ba_sign)
                ba_dist=np.zeros([len(nz_ba)],dtype=np.float64)
                ba_dist_d=cuda.to_device(ba_dist)
                find_change[math.ceil(len(nz_ba)/32),32](ba_size_d,ba_size_cum_d,nz_ba_d,self.bound_data_ordered_d,shape_d,self.max_dist_d,ba_change_d,ba_sign_d,ba_dist_d)
                cuda.synchronize()
                self.ba_change_h=ba_change_d.copy_to_host()
                self.ba_sign_h=ba_sign_d.copy_to_host()
                self.ba_dist_h=ba_dist_d.copy_to_host()
                print("count=",self.layer_count,ba_size_cum_[-1])
                print("abstraction complete.")
                break
            else:
                ba_size_cum_old=ba_size_cum_[-1]
                self.layer_count+=1
        self.ba_size=ba_size
        self.nz_ba=nz_ba
        self.bound_abstract_h=bound_abstract_h
        
    def do_abstract_one(self,ba_threshold=-1):
        """Finds one layer of abstraction."""        

        if ba_threshold==-1:
            if self.threshold_resolution==-1:
                print("Invalid threshold.")
                return
            else:
                threshold_d=cuda.to_device(self.max_dist_h*self.threshold_resolution)
        else:
            threshold_d=cuda.to_device(np.full(self.n_bounds,ba_threshold,dtype=np.float64))
            
        is_final=False
        bound_abstract_d=cuda.to_device(self.bound_abstract_h)
        shape_d=cuda.to_device(self.shape_h)
        #nz_ba=get_non_zeros(self.bound_abstract_h)
        nz_ba=self.bound_abstract_h[self.bound_abstract_h!=0]
        nz_ba_d=cuda.to_device(nz_ba)
            
        ba_size_d=cuda.to_device(self.ba_size)
        ba_size_cum_=np.cumsum(self.ba_size)
        ba_size_cum=np.delete(np.insert(ba_size_cum_,0,0),-1)
        ba_size_cum_d=cuda.to_device(ba_size_cum)
        
        ba_max_pd=np.zeros([len(nz_ba),2],np.float64)
        ba_max_pd_d=cuda.to_device(ba_max_pd)
        ba_size_cum_old=ba_size_cum_[-1]
        pd=np.zeros(1,dtype=np.float32)
        pd_d=cuda.to_device(pd)
        while 1:
            #find_ba_max_pd[math.ceil(len(nz_ba)/32),32](nz_ba_d,ba_size_d,self.bound_data_ordered_d,ba_max_pd_d,shape_d)
            n_segments=len(nz_ba_d)-1
            find_ba_max_pd_block[n_segments,TPB](nz_ba_d,ba_size_d,self.bound_data_ordered_d,ba_max_pd_d,shape_d)
            cuda.synchronize()
            find_next_ba[math.ceil(len(self.ba_size)/32),32](ba_max_pd_d,ba_size_d,ba_size_cum_d,bound_abstract_d,threshold_d,pd_d)
            #cuda.synchronize()

            bound_abstract_h=bound_abstract_d.copy_to_host()
            #nz_ba=get_non_zeros(bound_abstract_h)
            nz_ba=bound_abstract_h[bound_abstract_h!=0]
            nz_ba_d=cuda.to_device(nz_ba)
        
            ba_max_pd=np.zeros([len(nz_ba),2],np.float64)
            ba_max_pd_d=cuda.to_device(ba_max_pd)

            ba_size=ba_size_d.copy_to_host()
            ba_size_cum_=np.cumsum(ba_size)
            ba_size_cum=np.delete(np.insert(ba_size_cum_,0,0),-1)
            ba_size_cum_d=cuda.to_device(ba_size_cum)
            
            if ba_size_cum_[-1]==ba_size_cum_old:
                is_final=True
                print("abstraction complete.")
            else:
                self.layer_count+=1
            ba_change=np.zeros([len(nz_ba)],dtype=np.float64)
            ba_change_d=cuda.to_device(ba_change)
            ba_sign=np.zeros([len(nz_ba)],dtype=np.int32)
            ba_sign_d=cuda.to_device(ba_sign)
            ba_dist=np.zeros([len(nz_ba)],dtype=np.float64)
            ba_dist_d=cuda.to_device(ba_dist)
            find_change[math.ceil(len(nz_ba)/32),32](ba_size_d,ba_size_cum_d,nz_ba_d,self.bound_data_ordered_d,shape_d,self.max_dist_d,ba_change_d,ba_sign_d,ba_dist_d)
            cuda.synchronize()
            ba_sign_h=ba_sign_d.copy_to_host()
            self.ba_change_h=ba_change_d.copy_to_host()
            self.ba_sign_h=ba_sign_d.copy_to_host()
            self.ba_dist_h=ba_dist_d.copy_to_host()
            #print("count=",self.layer_count,ba_size_cum_[-1])        
            ba_size_cum_old=ba_size_cum_[-1]
            break
        self.ba_size=ba_size
        self.nz_ba=nz_ba
        self.bound_abstract_h=bound_abstract_h
        return is_final
        
    def get_sign(self):
        """Returns signatures for the current layer of abstraction."""
        return self.ba_sign_h
    
    def reset_abstract(self):
        """Resets abstraction."""
        if self.is_closed:
            self.ba_size=np.full(self.n_bounds,3,dtype=np.int32)
            self.layer_count=3
        else:
            self.ba_size=np.full(self.n_bounds,2,dtype=np.int32)
            self.layer_count=2
        self.bound_abstract_h=self.init_bound_abstract_h
        #self.nz_ba=get_non_zeros(self.init_bound_abstract_h)
        self.nz_ba=self.init_bound_abstract_h[self.init_bound_abstract_h!=0]
        self.ba_sign_h=np.zeros([len(self.nz_ba)],dtype=np.int32)
        
    def get_abstract(self):
        """Returns the current layer of abstraction."""
        return self.nz_ba
    
    def get_pd_change(self):
        """Returns change in perpendicular distance for the current layer of abstraction."""
        return self.pd_change
        
    def get_pd(self):
        """Returns perpendicular distance for the current layer of abstraction."""
        return self.pd
        
    def get_abstract_size(self):
        """Returns the number of abstract pixels for each boundary."""
        return self.ba_size
    
    def get_change(self):
        return self.ba_change_h
    
    def get_dist(self):
        return self.ba_dist_h
        
