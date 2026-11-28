"""Algorithm checks with measurable expectations, independent of recognition scores."""
import cv2
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from scipy.ndimage import convolve
from .edge_v3 import (SOBEL_X,SOBEL_Y,LAPLACIAN,BORDER,sobel,laplacian,smooth,
                      gaussian_kernel,detect,projection,vote,align_real,axis_angle)


def algorithm_checks(out=None):
    records=[]
    def check(name,expected,actual,passed):
        records.append(dict(test=name,expected=str(expected),actual=str(actual),status='PASS' if bool(passed) else 'FAIL'))
    yy,xx=np.mgrid[:128,:128]
    const=np.full((128,128),80,np.uint8)
    vertical=np.where(xx>=64,255,0).astype(np.uint8)
    horizontal=np.where(yy>=64,255,0).astype(np.uint8)
    diagonal=np.where(xx>=yy,255,0).astype(np.uint8)
    linear=(xx+yy).astype(np.float32)
    impulse=np.zeros((128,128),np.float32);impulse[64,64]=255
    thin=np.zeros((128,128),np.uint8);thin[:,64]=255
    rng=np.random.default_rng(42);noise=rng.integers(0,256,(128,128),dtype=np.uint8)
    images=dict(constant=const,vertical=vertical,horizontal=horizontal,diagonal=diagonal,
                linear=linear,impulse=impulse,thin_bright=thin,thin_dark=255-thin,seeded_noise=noise)
    check('sobel_kernels','outer-product derivative/smoothing',(SOBEL_X.tolist(),SOBEL_Y.tolist()),
          np.array_equal(SOBEL_X,np.outer([1,2,1],[-1,0,1])) and np.array_equal(SOBEL_Y,np.outer([-1,0,1],[1,2,1])))
    check('laplacian_kernel','4-neighbors, sum zero',LAPLACIAN.tolist(),np.array_equal(LAPLACIAN,[[0,1,0],[1,-4,1],[0,1,0]]) and LAPLACIAN.sum()==0)
    gx,gy=sobel(vertical);hx,hy=sobel(horizontal)
    check('gradient_direction_x','Gx>0,Gy=0 at rising vertical step',(gx[64,63],gy[64,63]),gx[64,63]>0 and gy[64,63]==0)
    check('gradient_direction_y','Gy>0 downwards,Gx=0',(hx[63,64],hy[63,64]),hy[63,64]>0 and hx[63,64]==0)
    check('atan2_image_axis','horizontal step -> +90deg',np.degrees(np.arctan2(hy[63,64],hx[63,64])),np.isclose(np.degrees(np.arctan2(hy[63,64],hx[63,64])),90))
    check('convolution_vs_correlation','convolution flips antisymmetric Sobel sign',float(np.max(abs(convolve(vertical.astype(float),SOBEL_X,mode='nearest')+gx))),np.allclose(convolve(vertical.astype(float),SOBEL_X,mode='nearest'),-gx))
    for name,image in images.items():
        x,y=sobel(image)
        reference_x=cv2.Sobel(image,cv2.CV_32F,1,0,ksize=3,borderType=BORDER)
        reference_y=cv2.Sobel(image,cv2.CV_32F,0,1,ksize=3,borderType=BORDER)
        check('sobel_opencv_'+name,'max difference <=1e-4',max(float(abs(x-reference_x).max()),float(abs(y-reference_y).max())),np.allclose(x,reference_x,atol=1e-4) and np.allclose(y,reference_y,atol=1e-4))
        reference=cv2.Laplacian(image,cv2.CV_32F,ksize=1,borderType=BORDER)
        check('laplacian_opencv_'+name,'max difference <=1e-4',float(abs(laplacian(image)-reference).max()),np.allclose(laplacian(image),reference,atol=1e-4))
    inverted_x,inverted_y=sobel(255-vertical)
    check('contrast_reversal','gradient changes sign, magnitude preserved',float(abs(inverted_x+gx).max()),np.allclose(inverted_x,-gx) and np.allclose(np.hypot(inverted_x,inverted_y),np.hypot(gx,gy)))
    check('laplacian_linear_interior','zero away from border',float(abs(laplacian(linear)[1:-1,1:-1]).max()),np.allclose(laplacian(linear)[1:-1,1:-1],0))
    li=laplacian(impulse)
    check('laplacian_impulse_signed','center=-1020, adjacent=255',(li[64,64],li[64,65]),li[64,64]==-1020 and li[64,65]==255)
    peaks=[]
    for sigma in (.5,.8,1.,1.5,2.):
        kernel=gaussian_kernel(sigma)
        check(f'gaussian_kernel_{sigma}','symmetric nonnegative sum=1',(kernel.shape,float(kernel.sum())),np.allclose(kernel,kernel[::-1,::-1]) and kernel.min()>=0 and np.isclose(kernel.sum(),1))
        check(f'gaussian_constant_{sigma}','constant preserved',float(abs(smooth(const,sigma).astype(float)-const).max()),np.allclose(smooth(const,sigma),const))
        sm=smooth(impulse,sigma);peaks.append(float(sm.max()))
        independent=cv2.filter2D(impulse,cv2.CV_32F,kernel.astype(np.float32),borderType=BORDER)
        expected=np.abs(cv2.Laplacian(independent,cv2.CV_32F,ksize=1,borderType=BORDER))
        actual=detect(impulse,'log',dict(sigma=sigma))
        check(f'log_independent_{sigma}','Gaussian2D then Laplacian ksize1, error<1e-4',float(abs(actual-expected).max()),np.allclose(actual,expected,atol=1e-4))
    check('sigma_changes_smoothing','impulse peak decreases as sigma increases',peaks,all(a>b for a,b in zip(peaks,peaks[1:])))
    check('log_reduces_impulse_response','smoothed peak < Laplacian impulse',float(detect(impulse,'log',dict(sigma=1.)).max()),detect(impulse,'log',dict(sigma=1.)).max()<abs(li).max())
    for name,image in [('constant',const),('horizontal',horizontal),('vertical',vertical),('diagonal',diagonal),('inverted',255-vertical),('thin_bright',thin),('thin_dark',255-thin),('noise',noise)]:
        edge=detect(image,'canny',dict(sigma=1.,low=50,high=100))
        check('canny_binary_'+name,'values subset {0,255}',np.unique(edge).tolist(),set(np.unique(edge))<={0.,255.})
        if name=='constant':check('canny_constant','no edges',int((edge>0).sum()),not edge.any())
        elif name in ('horizontal','vertical','diagonal','inverted'):check('canny_detects_'+name,'nonzero interior',int((edge[5:-5,5:-5]>0).sum()),edge[5:-5,5:-5].any())
    edge=detect(vertical,'canny',dict(sigma=1.,low=50,high=100))
    check('canny_step_thinning','<=2 edge pixels per interior row',int((edge[5:-5]>0).sum(1).max()),(edge[5:-5]>0).sum(1).max()<=2)
    # Feed controlled gradient maps to OpenCV NMS/hysteresis, bypassing smoothing.
    dx=np.zeros((64,64),np.int16);dy=np.zeros_like(dx)
    dx[8:50,16]=90;dx[8:14,16]=220;dx[20:40,44]=90
    hys=cv2.Canny(dx,dy,50,150,L2gradient=True)
    check('hysteresis_connected_weak','connected weak kept, independent weak absent',(int((hys[20:40,16]>0).sum()),int((hys[:,44]>0).sum())),hys[20:40,16].all() and not hys[:,44].any())
    thick=np.zeros_like(dx);thick[8:50,15:19]=220
    nms=cv2.Canny(thick,dy,50,150,L2gradient=True)
    check('nms_controlled_ridge','thick gradient ridge thinned to <=2px',int((nms[12:45]>0).sum(1).max()),0<(nms[12:45]>0).sum(1).max()<=2)
    low=detect(noise,'canny',dict(sigma=1.,low=25,high=50));high=detect(noise,'canny',dict(sigma=1.,low=100,high=300))
    check('canny_threshold_effect','outputs differ; low has more edges',(int((low>0).sum()),int((high>0).sum())),not np.array_equal(low,high) and (low>0).sum()>(high>0).sum())
    for det,params in [('sobel',{}),('laplacian',{}),('log',{'sigma':1}),('canny',{'sigma':1,'low':100,'high':200})]:
        check('constant_'+det,'zero response',float(detect(const,det,params).max()),not detect(const,det,params).any())
    small=np.array([[1,2],[3,4]],np.float32);expected=np.array([3,7,4,6],np.float32);expected/=np.linalg.norm(expected)
    check('projection_hand_calculation','L2([3,7,4,6])',projection(small).tolist(),np.allclose(projection(small),expected))
    check('projection_zero','all zero',projection(np.zeros((2,2))).tolist(),not projection(np.zeros((2,2))).any())
    check('magnitude_scaling','positive per-image factor cancels in L2',float(abs(projection(small)-projection(small*25.5)).max()),np.allclose(projection(small),projection(small*25.5)))
    colors=[np.array([[1,5],[0,2]]),np.array([[3,1],[2,1]]),np.array([[2,4],[1,8]])]
    check('rgb_maximum','[[3,5],[2,8]]',np.maximum.reduce(colors).tolist(),np.array_equal(np.maximum.reduce(colors),[[3,5],[2,8]]))
    check('euclidean','distance([0,0],[3,4])=5',np.linalg.norm([3,4]),np.linalg.norm([3,4])==5)
    cases=[('uniform',np.array([[.2],[1.],[1.2]]),np.array(['A','B','B']),[[0]],3,'uniform'),
           ('distance',np.array([[.2],[1.],[1.2]]),np.array(['A','B','B']),[[0]],3,'distance'),
           ('zero',np.array([[0.],[0.],[1.]]),np.array(['A','B','B']),[[0]],3,'distance'),
           ('tie',np.array([[-1.],[1.]]),np.array(['B','A']),[[0]],2,'uniform')]
    for name,X,y,q,k,weight in cases:
        model=KNeighborsClassifier(n_neighbors=k,weights=weight,metric='euclidean',algorithm='brute').fit(X,y)
        dist,ind=model.kneighbors(q);actual=vote(y[ind],dist,k,weight,sorted(set(y)))
        expected=model.predict(q)
        check('knn_vote_'+name,'same as sklearn '+str(expected),actual.tolist(),np.array_equal(actual,expected))
    for angle in (-12.,12.):
        image=np.zeros((128,128,3),np.uint8);cv2.ellipse(image,(64,64),(45,10),angle,0,360,(255,255,255),-1)
        aligned,valid,info=align_real(image)
        check(f'PCA_rotation_sign_{angle}','applied angle close to known image-axis tilt',(info['status'],info['applied_angle']),info['status']=='aligned' and abs(info['applied_angle']-angle)<2)
        yy2,xx2=np.where(cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY)>128);after,_=axis_angle(np.column_stack((xx2,yy2)))
        residual=abs((after+45)%90-45)
        check(f'PCA_rotation_residual_{angle}','residual tilt <2deg',residual,residual<2)
    table=pd.DataFrame(records)
    if out is not None:table.to_csv(out/'algorithm_verification.csv',index=False)
    if not table.status.eq('PASS').all():raise AssertionError(table[table.status.ne('PASS')].to_string(index=False))
    return table,images,dict(dx=dx,dy=dy,hysteresis=hys,nms=nms)
