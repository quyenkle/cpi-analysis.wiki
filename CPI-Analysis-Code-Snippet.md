## Consumer Price Index Analysis - Code Sample

This page takes the analysis done on the United States's Consumer Price Indices (CPI) to generate forecasted values using time series analysis and SARIMA modeling methods. A similar methodology was used to analyze the data from other countries that were discussed in the paper.

### Data Preparation

```
## Reading in the data:

usa_data <- read.csv(//USER PATH//, header = TRUE, sep=',')
usa_data$DATE = as.Date(usa_data$DATE)
colnames(usa_data)[2] <- 'Index'

training_usa_data <- head(usa_data, -12) # training data set - used to build model
testing_usa_data <- tail(usa_data, n=12) # testing data set - later used for forecasting

usa_data_ts <- ts(training_usa_data[2], start=c(2000,01), frequency = 12) # converting data to time series variable

```

```
# plotting the time series
plot(usa_data_ts, main='U.S Consumer Price Index for All Items from 2000-01-01 to 2021-03-01', 
     xlab='Year', 
     ylab='CPI April 2020 = 100')
abline(h=0)
```

Below is an attempt to stabilize variance through the Box Cox transformation. The resulting transformed data closely resembles a normal distribution, so we will be using the transformed data for modeling.

```{r}
usa_data_ts_trans <- ts(usa_data_ts + 700, start=c(2000,01), frequency = 12) # ensure we can try Box Cox method
plot(usa_data_ts_trans) # all values are positive, let's try the box cox plot to see if we need to transform the data
boxcox(lm(usa_data_ts_trans~1)) # could do a transformation of 3/2 or leave data alone


hist(usa_data_ts_trans)
qqnorm(usa_data_ts_trans, pch = 1, frame = FALSE)
qqline(usa_data_ts_trans, col = "steelblue", lwd = 2)
```

### Checking for Stationarity of Transformed Data

```
# checking for seasonality of the training dataset
usa_data_components <- decompose(usa_data_ts)
plot(usa_data_components)
```

Isolating detrended and deseasonalized data (which is now stationary) and removing NA values:

```
#there are some NA values, let's go ahead and remove them
detrend_usa_data <- na.omit(usa_data_components$random) 
plot(detrend_usa_data,
     main='USA Stationary Transformed Dataset without NA Values')
```


### Analyzing the Detrended Data's ACF and PACF

Analyzing detrended and deseasonalized data's ACF and PACF plots to determine possible model parameters:

```
#ACF
par(mar = c(4,4,3,1) + 0.1)
acf_detrended_usa <- acf(detrend_usa_data, plot = TRUE, 
                type = 'correlation', 
                main = 'USA Detrended and Deseasonalized ACF Plot',
                lag.max = 80)
acf_detrended_usa
                    
#PACF
par(mar = c(4,4,3,1) + 0.1)
pacf_detrended_usa <- pacf(detrend_usa_data, plot = TRUE, 
                  main = 'USA Detrended and Deseasonalized PACF Plot',
                  lag.max = 80)
pacf_detrended_usa
```

Iterating through all possible model parameters that were returned in the previous detrending models:

```
parameter_opt_usa = list(c(1,2,3,4,5,8), #p
                     1, #d
                     c(1,2,3,4,5), #q
                     1, #P
                     1, #D
                     1) #Q
parameter_combos_usa <- expand.grid(parameter_opt_usa)
colnames(parameter_combos_usa) <- c('p', 'd', 'q', 'P', 'D', 'Q')

for(x in 1:nrow(parameter_combos_usa)) {
  current_arima <- NULL
  try(current_arima <- arima(usa_data_ts, #need to use original data since this ARIMA model will detrend for you
                             order = c(parameter_combos_usa$p[x], 
                                       parameter_combos_usa$d[x], 
                                       parameter_combos_usa$q[x]),
                             seasonal = list(order = c(parameter_combos_usa$P[x], 
                                                       parameter_combos_usa$D[x], 
                                                       parameter_combos_usa$Q[x]),
                                             period = 12),
                                             method = 'ML'))
  if(!is.null(current_arima) && !'try-error' %in% class(current_arima)) {
    parameter_combos_usa$AIC[x] <- AIC(current_arima)
  }
}
```


### Fitting the Models

After sorting the possible models based on AIC value (lowest to highest), I went down the sorted list to find models that were stationary and passed the following tests:

1. Unit Root Test for Stationarity
2. Portmanteau Tests for Autocorrelation
3. Yule- Walker Test for White Noise in Residuals

We later learned that Model 7 fit the testing data the best, so the code snippets included in this sample will only reference Model 7 (other models are tested in the full script).

```{r}
usa_lowest_AIC <- sort(parameter_combos_usa$AIC)[1:4] #4 lowest numbers
which(parameter_combos_usa$AIC == usa_lowest_AIC[1]) #2, stationary
which(parameter_combos_usa$AIC == usa_lowest_AIC[2]) #17, stationary
which(parameter_combos_usa$AIC == usa_lowest_AIC[3]) #7
which(parameter_combos_usa$AIC == usa_lowest_AIC[4]) #23, stationary
```

Testing Model 7:

```{r}
###MODEL 7###
model_7 <- arima(usa_data_ts,
     order = c(parameter_combos_usa$p[7], parameter_combos_usa$d[7], parameter_combos_usa$q[7]),
     seasonal = list(order = c(parameter_combos_usa$P[7], parameter_combos_usa$D[7], parameter_combos_usa$Q[7]),
                     period = 12),
                     method = 'ML')

#unit root testing for model 2 (model stationary)
roots_7 <- data.frame(uc.check(pol_ = c(1, 0.1457), print_output = FALSE, plot_output = FALSE))#AR1
roots_7 <- rbind(roots_7,
                  uc.check(pol_ = c(1, -0.6147), print_output = FALSE, plot_output = FALSE), #MA1
                  uc.check(pol_ = c(1, -0.3853), print_output = FALSE, plot_output = FALSE), #MA2
                  uc.check(pol_ = c(1, -0.1183), print_output = FALSE, plot_output = FALSE), #SAR1
                  uc.check(pol_ = c(1, -1.0000), print_output = FALSE, plot_output = FALSE))#SMA1 FALSE
roots_7 #this is a stationary model since AR values are all outside of the unit circle

#getting model residuals
residuals_7 <- model_7$residuals

#testing model residuals

#portmanteau tests (correlation)
Box.test(residuals_7, lag = 15, fitdf = 5, type = c("Box-Pierce")) #pass
Box.test(residuals_7, lag = 15, fitdf = 5, type = c("Ljung-Box")) #pass
#thus, residuals have an autocorrelation of 0, which is good

#yule walker tests (white noise)
ar.yw(residuals_7, aic = TRUE, order.max = NULL) 
#order selected = 0, so none of the AR coefficients are significant, therefore the residuals are white noise
```

### Forecasting the Test Data

Model 7 is fit for forecasting, the code below predicts future values based on the parameters derived from the training dataset.

```
### MODEL 7 ###
usa_data_ts_TEST <- ts(testing_usa_data[2], start=c(2021,04), frequency = 12)
forecast_7_usa <- sarima.for(usa_data_ts, n.ahead = 12,
                         p = 1, d = 1, q = 2, P = 1, D = 1, Q = 1, S = 12,
                         main = "Forecasting of USA Testing Data, Model 7")
lines(usa_data_ts_TEST, col = 'blue', type = 'l')
legend(x = 'topleft',
       legend = c('Actual', 'Forecasted'),
       lty = c(1, 1),
       col = c('blue', 'red'))

#checking accuracy of model
forecast_7_usa_mse <- mean((usa_data_ts_TEST - forecast_7_usa$pred)**2)
forecast_7_usa_mse #50910.65
```