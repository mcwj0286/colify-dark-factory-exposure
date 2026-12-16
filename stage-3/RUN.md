# Exposure — Stage 3

## Build and Run (Single Command)

Build the image and start the service on `0.0.0.0:<port>` with persistent `/data` storage and no outbound network required at runtime:

```bash
docker build -t exposure-stage3 . && docker run --rm -e PORT=8000 -p 8000:8000 -v exposure_data:/data exposure-stage3
```

To run on a custom port `<port>`:

```bash
docker build -t exposure-stage3 . && docker run --rm -e PORT=<port> -p <port>:<port> -v exposure_data:/data exposure-stage3
```

### Environment Variables

- `PORT`: Listening TCP port (default `8000`).
- `DATA_DIR`: Directory storing `exposure.db` (default `/data`).
