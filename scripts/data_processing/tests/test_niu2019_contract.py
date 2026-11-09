import json
from pathlib import Path
import subprocess
import sys
import unittest
from scripts.data_processing.niu2019_contract import input_signature


class ContractTests(unittest.TestCase):
    def test_standalone_without_site_or_numerical_dependencies(self):
        path=Path(__file__).parents[1]/'niu2019_contract.py'
        script="import runpy,json; c=runpy.run_path(%r); print(json.dumps(c['input_signature']([200,300,400])))" % str(path)
        result=subprocess.run([sys.executable,'-S','-c',script],check=True,text=True,capture_output=True)
        self.assertEqual(json.loads(result.stdout),input_signature([200,300,400]))

    def test_reject_invalid_frequency_axes(self):
        for frequencies in (None,[],[200,200],[201,200],[float('nan')],[float('inf')],[-1],'200'):
            with self.assertRaises(ValueError):input_signature(frequencies)


if __name__=='__main__':unittest.main()
