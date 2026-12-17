# Order of Operations Between Projects:
## Zoo API:
- Request logging with structlog
    - request storing to table?
- Rate limiting per API key
- Readme for API

## Zoo Model
- Update training data to both structured lines but time based
- Update training script if needed based on changes
- Add logging callback to store parameters alongside checkpoints
- Model promotion and register jobs
- Model tuning script? Not essential. Above are the important pieces
- Custom model loading pyfunc style function? Need to investigate. Could also merge model and adapter and log to mlflow

## Zoo API Again
- Adjust prompt to model based on new structure
- Update response schema
- Update model service
- Update stream and batch endpoints
