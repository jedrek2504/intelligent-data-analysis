# Task 6 - Recurrent neural networks

**What the task is about:** predicting a time series with recurrent networks. Data: the Jena climate dataset (14 weather parameters every 10 minutes, 2009-2016). The network gets one day of history (144 steps x 14 features) and predicts the temperature at a given time ahead. The base model is a `SimpleRNN`; the task is to replace it with LSTM, compare the two, experiment with the structure, vary the prediction horizon and extend the observation history.

See [Recurrent_network.ipynb](Recurrent_network.ipynb) for the code, results and conclusions.

`jena_climate_2009_2016.csv` (42 MB) is not tracked in git - take it from the task zip or https://s3.amazonaws.com/keras-datasets/jenaclimate2009_2016.csv.zip.
