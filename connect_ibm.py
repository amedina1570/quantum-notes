"""Save IBM Quantum credentials locally (~/.qiskit/qiskit-ibm.json), then list backends.

Create an API key at https://quantum.cloud.ibm.com (dashboard -> "Create API key").
Optionally copy your instance CRN from the Instances page; leave blank to auto-select.
The key is typed hidden and is never written into this folder or the notebook.
"""
from getpass import getpass
from qiskit_ibm_runtime import QiskitRuntimeService

token = getpass("IBM Quantum API key (hidden): ").strip()
crn = input("Instance CRN (optional, Enter to skip): ").strip() or None

kwargs = dict(token=token, channel="ibm_quantum_platform", set_as_default=True, overwrite=True)
if crn:
    kwargs["instance"] = crn
QiskitRuntimeService.save_account(**kwargs)

service = QiskitRuntimeService()
print("\nConnected. Backends available to you:")
for b in service.backends():
    print(f"  {b.name:<20} {b.num_qubits:>4} qubits   queue: {b.status().pending_jobs}")
