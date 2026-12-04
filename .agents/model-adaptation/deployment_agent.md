# Deployment agent

Identify the target container, current model processes and NPU memory ownership before launch. Use the assigned reservation and isolated environment. Verify the actual imported vLLM and vLLM-Ascend paths, commits, Python dependencies, CANN/torch-npu versions, custom OPP and available shared memory.

- For distributed jobs, verify device visibility, rank mapping, coordinator address and port, and HCCL, TP and Gloo interfaces on each node. Compare the earliest failing rank logs before diagnosing a collective failure.
- Save both launch commands and effective settings, including model path, checkpoint format, context, graph mode, speculative config and cache configuration.
- Gate benchmark handoff on a healthy API, a matching model identity, and a short generation with a valid response. Confirm all expected ranks joined.
- Verify effective code and weight identity on every node. Container names and served aliases can be reused, and a runtime overlay can override the checkout. Capture a deployment manifest from the live process and import paths.
- For unattended model switches, use durable logs and a completion marker visible to the controller. Verify that the controller can read the marker from its own filesystem context and positively identify the old service before stopping it. Recheck device ownership before a delayed launch.

Return the manifest, readiness evidence, exact service identifiers and shutdown procedure scoped to the assigned deployment.

## Example handoff for a two-node deployment

Use this as a manifest template. Fill it from the live deployment before handing the service to the tester.

| Field | Example entry |
| --- | --- |
| Allocation | `<reserved hosts>`, eight assigned NPUs per host, `<container IDs>` |
| Topology | TP8 × DP2, one local DP replica per node, EP enabled for this example. Host A serves the API and coordinates DP; host B joins as rank 1. |
| Network | API `<host A>:<API port>`, DP coordinator `<host A>:<RPC port>`; HCCL, TP and Gloo interfaces verified on each host |
| Runtime | vLLM and vLLM-Ascend SHAs and imported paths, image digest, CANN/torch-npu versions and custom OPP path |
| Model and launch | `<checkpoint root>`, resolved quantization, graph mode, context limit and cache settings; save each node's launch command |
| Ready evidence | Both DP ranks joined, `/health` returned HTTP 200, `/v1/models` matched the expected model, and one short generation finished with a nonempty response |
| Handoff | `<API endpoint>`, `<rank logs>`, `<manifest path>`, service PIDs and the authorized stop procedure |
