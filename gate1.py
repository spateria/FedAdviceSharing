# Entry point: python -I gate1.py <seed> [...]  (adds this folder to sys.path, then runs ct.gate1)
import sys, os, runpy; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); runpy.run_module('ct.gate1', run_name='__main__')
