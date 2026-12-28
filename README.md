# Options Pricing Models
An options pricing package currently containing a simple Black-Scholes model and Greeks calculator. The aim of the project is to contain multiple models as a usable python package. This project is also my first time creating a project utilising Claude alongside for organization and learning concepts. However all code is handwritten, as the aim of the project is to help learn the model concepts and how to implement them as a package.

The *Analysis* folder contains a Jupyter Notebook containing error analysis for testing of Greeks calculations by numerical differentiation, including choice of small step *h* value and relative and absolute tolerances.


## Skills

This project aims to implement more complex concepts with python, alongside a more structured overall project. Learning about the models themselves is also vital to implementing them. Skills developed include:

* Creation of python packages, including distribution by PyPI.
* Unit testing of functions and models to catch bugs and check implementation.
* Learning methods and models of options pricing, i.e Black-Scholes and Greeks.
* Numerical methods with error analysis i.e Numerical Differentiation
* Use of Claude AI for explaining model concepts, project structuring, and concept suggestions. 

## Version History

* 0.52 (28/12/26)
    * Full Greeks unit testing
    * Added .gitattributes

* 0.51
    * Numerical methods for calculating Greeks
    * Numerical greeks testing with error analysis 

* 0.5
    * Black-Scholes unit testing rewrite with BoundsTest function
    * Added Greeks calculator with unit testing for static examples, parity and the B-S PDE

* 0.4
    * Further unit testing including zero value continuity and strike convexity
    * Added docstrings
    
* 0.3
    * Changed Black-Scholes model to include Continuous dividend yield q
    * Added unit tests for B-S model including static examples, parity checks and bounds checks.

* 0.2
    * Edge case and invalid input handling in B-S model
    * Restructuring of files to create python package

* 0.1
    * Initial Black-Scholes functions
