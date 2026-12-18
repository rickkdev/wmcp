# World Model Context Protocol (WMCP) 0.1

WMCP gives planners a common interface to models of action-conditioned dynamics.
It specifies the wire interface, not how a world model is trained or how a planner
chooses actions. Version 0.1 is experimental. MUST and SHOULD are normative.

## Transport and envelope

Each exchange is one UTF-8 JSON-RPC 2.0 request and one response. A request MUST
be an object with `jsonrpc: "2.0"`, a string or integer `id`, a string `method`,
and object `params` (which can be omitted for parameterless methods). A response
MUST echo the ID and contain exactly one of `result` or `error`. A request
without a valid ID, or unparseable JSON, gets a null ID. Notifications and JSON-RPC
envelope batches are not supported; tensor batches are supported instead.

- **stdio**: one JSON object per LF-terminated line in each direction, with
  no logs on stdout. Clients SHOULD send one request at a time.
- **HTTP**: POST to the configured RPC URL (the SDK serves `/wmcp`), with
  `Content-Type: application/json`. The server returns HTTP 200 with an
  `application/json` body for both success and JSON-RPC errors. HTTP routing,
  framing and content-type failures may use HTTP status codes instead.

The service is stateless at the protocol level: `initialize` is capability
negotiation, not a session allocation; `reset` provides an initial observation
and does not invalidate previously issued latents. The client MUST first call
`initialize` for each new connection or URL it uses and proceed only if the
returned version matches. A server MUST accept independent calls (for example
over separate HTTP connections).

## Spaces and tensors

A space is `{"shape":[...], "dtype":"float32", "low":-1, "high":1}`.
Shape MUST contain at least one positive dimension; dtype MUST be `float32`
or `float64`. `low` and `high` are optional **scalar** inclusive bounds
applied to all components; absent means unbounded. If both are present,
`low <= high`. All values MUST be finite in the declared dtype and inside
any declared bounds, for inputs and outputs alike. JSON numbers MUST be
convertible to the applicable dtype without overflow. Values and bounds are
compared after rounding to the declared dtype.

A tensor in a request or result uses either of these forms:

- A rectangular nested JSON array of numbers; dtype is inferred from its
  space (or from the method for scores). Booleans are not numbers.
- `{"encoding":"base64","dtype":"float32","shape":[2,2],"data":"..."}`.
  Data MUST be padded standard Base64 of contiguous row-major, little-endian
  IEEE 754 values, with byte length exactly matching shape times dtype size.
  Shape and dtype MUST match the method and space.

Servers MUST accept both forms, including in the same request; clients MUST be
able to read both. The SDK defaults to JSON output. No NaN or Infinity is allowed.
Batch and horizon axes are explicit, even at size one; there is no implicit
broadcasting. Tensor sizes MUST be nonzero. The capability limits `max_batch`
and `max_horizon` are positive integers.

## Methods

The method names below are literal. `O`, `A`, and `L` denote the observation,
action and latent shapes. `B` and `H` are positive batch and horizon sizes,
bounded by the advertised limits. A shape like `[B,*O]` prepends a batch axis.

| Method | Params | Result |
| --- | --- | --- |
| `initialize` | `version` (string) | `version`, `name`, `spaces` (keys `observation`, `action`, `latent`), `max_batch`, `max_horizon`, `optional_methods` (array of advertised optional method names) |
| `encode` | `observation`: `[B,*O]` | `latent`: `[B,*L]` |
| `predict` | `latent`: `[B,*L]`, `actions`: `[B,H,*A]` | `latents`: `[B,H,*L]` |
| `score` | `latent`, `goal`: both `[B,*L]` | `cost`: `[B]`, float64, lower is better |
| `decode` (optional) | `latent`: `[B,*L]` | `observation`: `[B,*O]` |
| `reset` (optional) | none | `observation`: `[1,*O]` |
| `sample_actions` (optional) | `batch`, `horizon`: integers | `actions`: `[B,H,*A]` |

Each predicted timestep is the latent **after** applying that timestep's action;
the input latent is not returned as an extra timestep. Batch elements are independent;
predict does not advance real environment state. Score is model-defined, may
be negative, and measures a candidate latent relative to its corresponding
goal latent. Decode need not invert encode exactly. Sampled actions must
respect bounds but are not required to follow a particular distribution.

Missing or unexpected parameter fields are invalid. Clients MUST ignore unknown
result fields. Servers MUST implement all required methods, advertise only
implemented optional methods, and reject unknown or unimplemented methods.
A successful initialize MUST report the requested version. A server cannot
silently negotiate a different version.

## Errors and conformance

Errors contain integer `code` and string `message`, with optional `data`.

| Code | Meaning |
| --- | --- |
| -32700 | Parse error (invalid JSON or UTF-8) |
| -32600 | Invalid request envelope |
| -32601 | Method not found |
| -32602 | Invalid params, tensor, out-of-bounds value, or size limit exceeded |
| -32603 | Internal error (including invalid model outputs) |
| -32001 | Unsupported WMCP version |

The schema in [schema/messages.schema.json](schema/messages.schema.json) covers
the request and response shapes. Cross-tensor constraints (such as matching
batch sizes, advertised spaces, and version agreement) are enforced by the
implementation in addition to schema validation. Look under `$defs/results`
for the result schema corresponding to a particular request's method;
JSON-RPC result envelopes themselves have no method field.

The conformance CLI sends valid probes, exercises both input encodings,
checks advertised optional methods, and verifies representative error cases.
It is a smoke test of the wire interface, not proof of model quality,
determinism, or full compliance. Transports are intended for trusted local
use; use an authenticated gateway for remote exposure.
