#!/usr/bin/env python3

import signal as sg
sg.signal(sg.SIGINT, sg.SIG_DFL)

import os
import sys
sys.path.append ( \
                    os.path.split   ( \
                                        os.path.dirname(sys.path[0])
                                    )[0]
                )

class Registry(object):
    def __init__(self_, name_):
        self_.name       = name_
        self_.dictionary = dict()

    def add(self_, module_):
        if module_.__name__ in self_.dictionary:
            raise KeyError('{} Already Registered in {}'.format(module_.__name__, self_.name))
        
        # Add New Module to Dictionary
        self_.dictionary[module_.__name__] = module_

        return module_

    def build(self_, module_, config_ = {}):
        arguments = config_.copy()

        if isinstance(module_, str):
            if module_ not in self_.dictionary:
                raise KeyError('{} Not in the {} Registry'.format(module_, self_.name))
            
            # Everything OK - Return the Module
            return self_.dictionary[module_](**arguments)
        else:
            raise TypeError('Module Must Be a String')

# Add a New Registry
environments = Registry('environments')
agents       = Registry('agents'      )
