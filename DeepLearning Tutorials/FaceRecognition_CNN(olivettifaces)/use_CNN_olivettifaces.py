# -*-coding:utf8-*-#
"""
Function of this program:
In train_CNN_olivettifaces.py, we have trained the model and saved its parameters. These saved parameters are then used to initialize the CNN model.
In this way, we obtain a usable CNN system. By inputting a face image into this CNN system, it can predict the class (category) of the face image.

Author: wepon (http://2hwp.com
)
Explanation article for this code: http://blog.csdn.net/u012162613/article/details/43277187
"""

import os
import sys
import cPickle

import numpy
from PIL import Image

import theano
import theano.tensor as T
from theano.tensor.signal import downsample
from theano.tensor.nnet import conv


# Load the previously saved training parameters
# layer0_params ~ layer3_params each contain W and b
# layer*_params[0] is W (weights), layer*_params[1] is b (bias)
def load_params(params_file):
    f=open(params_file,'rb')
    layer0_params=cPickle.load(f)
    layer1_params=cPickle.load(f)
    layer2_params=cPickle.load(f)
    layer3_params=cPickle.load(f)
    f.close()
    return layer0_params,layer1_params,layer2_params,layer3_params

# Load the image, return face data as a numpy.array along with the corresponding label
def load_data(dataset_path):
    img = Image.open(dataset_path)
    img_ndarray = numpy.asarray(img, dtype='float64')/256

    faces=numpy.empty((400,2679))
    for row in range(20):
	   for column in range(20):
		faces[row*20+column]=numpy.ndarray.flatten(img_ndarray [row*57:(row+1)*57,column*47:(column+1)*47])

    label=numpy.empty(400)
    for i in range(40):
	label[i*10:i*10+10]=i
    label=label.astype(numpy.int)
    
    return faces,label



"""
In train_CNN_olivettifaces, LeNetConvPoolLayer, HiddenLayer, and LogisticRegression are randomly initialized.
Below, they are redefined as versions that can be initialized using given parameters.
"""
class LogisticRegression(object):
    def __init__(self, input, params_W,params_b,n_in, n_out):
        self.W = params_W
        self.b = params_b
        self.p_y_given_x = T.nnet.softmax(T.dot(input, self.W) + self.b)
        self.y_pred = T.argmax(self.p_y_given_x, axis=1)
        self.params = [self.W, self.b]

    def negative_log_likelihood(self, y):
        return -T.mean(T.log(self.p_y_given_x)[T.arange(y.shape[0]), y])

    def errors(self, y):
        if y.ndim != self.y_pred.ndim:
            raise TypeError(
                'y should have the same shape as self.y_pred',
                ('y', y.type, 'y_pred', self.y_pred.type)
            )
        if y.dtype.startswith('int'):
            return T.mean(T.neq(self.y_pred, y))
        else:
            raise NotImplementedError()


class HiddenLayer(object):
    def __init__(self, input, params_W,params_b, n_in, n_out,
                 activation=T.tanh):
        self.input = input
        self.W = params_W
        self.b = params_b

        lin_output = T.dot(input, self.W) + self.b
        self.output = (
            lin_output if activation is None
            else activation(lin_output)
        )
        self.params = [self.W, self.b]

	
#（conv+maxpooling）
class LeNetConvPoolLayer(object):
    def __init__(self,  input,params_W,params_b, filter_shape, image_shape, poolsize=(2, 2)):
        assert image_shape[1] == filter_shape[1]
        self.input = input
        self.W = params_W
        self.b = params_b
        
        conv_out = conv.conv2d(
            input=input,
            filters=self.W,
            filter_shape=filter_shape,
            image_shape=image_shape
        )
        
        pooled_out = downsample.max_pool_2d(
            input=conv_out,
            ds=poolsize,
            ignore_border=True
        )
        self.output = T.tanh(pooled_out + self.b.dimshuffle('x', 0, 'x', 'x'))
        self.params = [self.W, self.b]


"""
Initialize the CNN using the previously saved parameters to obtain a trained CNN model,
and then use this model to test images.

Note: n_kerns must be consistent with the model used during training.
dataset is the path to the images you want to test, and params_file is the path
to the parameter file saved during training.
"""
def use_CNN(dataset='olivettifaces.gif',params_file='params.pkl',nkerns=[5, 10]):   
    
  # Load the test images; here the entire olivettifaces.gif is loaded (i.e., all samples),
# resulting in faces and labels
    faces,label=load_data(dataset)
    face_num = faces.shape[0]  # Number of face images
  
   # Load parameters
    layer0_params,layer1_params,layer2_params,layer3_params=load_params(params_file)
    
    x = T.matrix('x')  # Use variable x to represent the input face data, which serves as the input to layer0

######################
# Initialize the parameters W and b of each layer using the loaded parameters
######################
    layer0_input = x.reshape((face_num, 1, 57, 47)) 
    layer0 = LeNetConvPoolLayer(
        input=layer0_input,
        params_W=layer0_params[0],
        params_b=layer0_params[1],
        image_shape=(face_num, 1, 57, 47),
        filter_shape=(nkerns[0], 1, 5, 5),
        poolsize=(2, 2)
    )

    layer1 = LeNetConvPoolLayer(
        input=layer0.output,
        params_W=layer1_params[0],
        params_b=layer1_params[1],
        image_shape=(face_num, nkerns[0], 26, 21),
        filter_shape=(nkerns[1], nkerns[0], 5, 5),
        poolsize=(2, 2)
    )

    layer2_input = layer1.output.flatten(2)
    layer2 = HiddenLayer(
        input=layer2_input,
        params_W=layer2_params[0],
        params_b=layer2_params[1],
        n_in=nkerns[1] * 11 * 8,
        n_out=2000,      
        activation=T.tanh
    )

    layer3 = LogisticRegression(input=layer2.output, params_W=layer3_params[0],params_b=layer3_params[1],n_in=2000, n_out=40)   
     
 # Define theano.function, with x as input and layer3.y_pred (i.e., predicted class) as output
f = theano.function(
    [x],    # The input of function must be a list, even if there is only one input
    layer3.y_pred
)

# Predicted classes
pred = f(faces)

# Compare predicted classes (pred) with true labels (label) and output misclassified images
for i in range(face_num): 
    if pred[i] != label[i]:
        print('picture: %i is person %i, but mis-predicted as person %i' % (i, label[i], pred[i]))


if __name__ == '__main__':
    use_CNN()


"""
Some notes on understanding theano.function (may not be entirely correct; revisit after deeper understanding):

In Theano, computation only happens after defining a function with inputs and outputs.
For example, in use_CNN, even if we pass faces as input while defining layer0 and build layer1 to layer3,
we still cannot directly use layer3.y_pred to get the predicted class.

This is because in Theano, layer0 to layer3 only define a "graph" relationship.
Defining these layers just builds the computational graph, but without a function, no computation is executed.

This is why we define x:
    x = T.matrix('x')

Then use variable x as the input to layer0.

Finally, define a function:
f = theano.function(
        [x],    # The input must be a list, even if there is only one input
        layer3.y_pred
    )

Here, x is the input and layer3.y_pred is the output.
When calling f(faces), we obtain the prediction results.
"""
