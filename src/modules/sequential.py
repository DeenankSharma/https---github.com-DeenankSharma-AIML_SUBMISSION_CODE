from .module import Module

class Sequential(Module):
    def __init__(self, modules):
        # It is good practice to initialize the parent class
        super().__init__() 
        self.modules = modules

    def forward(self, x):
        # print('Forward pass... ')
        # print('------------------------------------------------- ')
        for m in self.modules:
            # Combined print statement using f-string
            print(f"{m.name}:: {x.get_shape().as_list()}")
            x = m.forward(x)
        
        # print('------------------------------------------------- ')
        return x

    def lrp(self, R):
        # print('Backpropagating relevances... ')
        # print('------------------------------------------------- ')
        
        # Iterate through modules in reverse order
        for m in self.modules[::-1]:
            # Combined print statement using f-string
            print(f"{m.name}:: {R.get_shape().as_list()}")
            R = m.lrp(R)
            
        # print('------------------------------------------------- ')
        return R