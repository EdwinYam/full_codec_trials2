# No-Loss Leaderboard

| codec   |   bitrate_kbps |   pesq_nb |   stoi | status   |   enc_params |    enc_flops_s |   enc_wmops |   rtf_enc_cpu1 |   rtf_enc_cpu4 |   rtf_enc_gpu |   dec_params |    dec_flops_s |   dec_wmops |   rtf_dec_cpu1 |   rtf_dec_cpu4 |   rtf_dec_gpu |   algo_latency_ms | latency_ok   |
|---------|----------------|-----------|--------|----------|--------------|----------------|-------------|----------------|----------------|---------------|--------------|----------------|-------------|----------------|----------------|---------------|-------------------|--------------|
| mimi    |         1.1000 |    3.7132 | 0.9425 | OK       |     12628256 | 105744812.0000 |    105.7448 |         0.0056 |         0.0056 |        0.0055 |     14724641 | 105744812.0000 |    105.7448 |            inf |            inf |        0.0046 |          160.0000 | False        |

---

# Robustness Table

## GILBERT_ELLIOTT / codec_frame

| codec   |   loss_rate |   burst_length | drop_policy     | plc_method   |   pesq_nb |   stoi |   delta_pesq |   delta_stoi | status   |
|---------|-------------|----------------|-----------------|--------------|-----------|--------|--------------|--------------|----------|
| mimi    |      0.0300 |         2.0000 | importance_drop | repeat_last  |    3.4348 | 0.9261 |      -0.2784 |      -0.0165 | OK       |
| mimi    |      0.0300 |         2.0000 | importance_drop | token_interp |    3.3853 | 0.9212 |      -0.3280 |      -0.0214 | OK       |
| mimi    |      0.0300 |         2.0000 | importance_drop | zero_fill    |    3.4179 | 0.9254 |      -0.2954 |      -0.0171 | OK       |
| mimi    |      0.0300 |         2.0000 | random_drop     | repeat_last  |    3.5196 | 0.9314 |      -0.1936 |      -0.0112 | OK       |
| mimi    |      0.0300 |         2.0000 | random_drop     | token_interp |    3.4394 | 0.9245 |      -0.2738 |      -0.0180 | OK       |
| mimi    |      0.0300 |         2.0000 | random_drop     | zero_fill    |    3.4695 | 0.9294 |      -0.2437 |      -0.0132 | OK       |
| mimi    |      0.0300 |         4.0000 | importance_drop | repeat_last  |    3.4748 | 0.9290 |      -0.2385 |      -0.0136 | OK       |
| mimi    |      0.0300 |         4.0000 | importance_drop | token_interp |    3.4331 | 0.9251 |      -0.2801 |      -0.0174 | OK       |
| mimi    |      0.0300 |         4.0000 | importance_drop | zero_fill    |    3.4626 | 0.9285 |      -0.2507 |      -0.0140 | OK       |
| mimi    |      0.0300 |         4.0000 | random_drop     | repeat_last  |    3.5410 | 0.9329 |      -0.1722 |      -0.0097 | OK       |
| mimi    |      0.0300 |         4.0000 | random_drop     | token_interp |    3.4783 | 0.9276 |      -0.2350 |      -0.0150 | OK       |
| mimi    |      0.0300 |         4.0000 | random_drop     | zero_fill    |    3.5074 | 0.9317 |      -0.2058 |      -0.0109 | OK       |
| mimi    |      0.0300 |         6.0000 | importance_drop | repeat_last  |    3.6463 | 0.9384 |      -0.0669 |      -0.0042 | OK       |
| mimi    |      0.0300 |         6.0000 | importance_drop | token_interp |    3.6323 | 0.9379 |      -0.0809 |      -0.0047 | OK       |
| mimi    |      0.0300 |         6.0000 | importance_drop | zero_fill    |    3.6504 | 0.9386 |      -0.0629 |      -0.0039 | OK       |
| mimi    |      0.0300 |         6.0000 | random_drop     | repeat_last  |    3.6481 | 0.9391 |      -0.0651 |      -0.0035 | OK       |
| mimi    |      0.0300 |         6.0000 | random_drop     | token_interp |    3.6376 | 0.9383 |      -0.0756 |      -0.0042 | OK       |
| mimi    |      0.0300 |         6.0000 | random_drop     | zero_fill    |    3.6530 | 0.9391 |      -0.0602 |      -0.0034 | OK       |
| mimi    |      0.0500 |         2.0000 | importance_drop | repeat_last  |    3.1200 | 0.9020 |      -0.5932 |      -0.0406 | OK       |
| mimi    |      0.0500 |         2.0000 | importance_drop | token_interp |    3.0072 | 0.8921 |      -0.7060 |      -0.0504 | OK       |
| mimi    |      0.0500 |         2.0000 | importance_drop | zero_fill    |    3.0955 | 0.9016 |      -0.6178 |      -0.0410 | OK       |
| mimi    |      0.0500 |         2.0000 | random_drop     | repeat_last  |    3.2686 | 0.9150 |      -0.4446 |      -0.0275 | OK       |
| mimi    |      0.0500 |         2.0000 | random_drop     | token_interp |    3.1082 | 0.9002 |      -0.6050 |      -0.0424 | OK       |
| mimi    |      0.0500 |         2.0000 | random_drop     | zero_fill    |    3.1829 | 0.9115 |      -0.5303 |      -0.0310 | OK       |
| mimi    |      0.0500 |         4.0000 | importance_drop | repeat_last  |    3.3961 | 0.9235 |      -0.3171 |      -0.0191 | OK       |
| mimi    |      0.0500 |         4.0000 | importance_drop | token_interp |    3.3316 | 0.9184 |      -0.3816 |      -0.0241 | OK       |
| mimi    |      0.0500 |         4.0000 | importance_drop | zero_fill    |    3.3822 | 0.9230 |      -0.3310 |      -0.0196 | OK       |
| mimi    |      0.0500 |         4.0000 | random_drop     | repeat_last  |    3.4772 | 0.9288 |      -0.2360 |      -0.0137 | OK       |
| mimi    |      0.0500 |         4.0000 | random_drop     | token_interp |    3.3834 | 0.9216 |      -0.3298 |      -0.0209 | OK       |
| mimi    |      0.0500 |         4.0000 | random_drop     | zero_fill    |    3.4304 | 0.9269 |      -0.2828 |      -0.0157 | OK       |
| mimi    |      0.0500 |         6.0000 | importance_drop | repeat_last  |    3.4748 | 0.9290 |      -0.2385 |      -0.0136 | OK       |
| mimi    |      0.0500 |         6.0000 | importance_drop | token_interp |    3.4331 | 0.9251 |      -0.2801 |      -0.0174 | OK       |
| mimi    |      0.0500 |         6.0000 | importance_drop | zero_fill    |    3.4626 | 0.9285 |      -0.2507 |      -0.0140 | OK       |
| mimi    |      0.0500 |         6.0000 | random_drop     | repeat_last  |    3.5410 | 0.9329 |      -0.1722 |      -0.0097 | OK       |
| mimi    |      0.0500 |         6.0000 | random_drop     | token_interp |    3.4783 | 0.9276 |      -0.2350 |      -0.0150 | OK       |
| mimi    |      0.0500 |         6.0000 | random_drop     | zero_fill    |    3.5074 | 0.9317 |      -0.2058 |      -0.0109 | OK       |
| mimi    |      0.1000 |         2.0000 | importance_drop | repeat_last  |    2.4552 | 0.8424 |      -1.2580 |      -0.1002 | OK       |
| mimi    |      0.1000 |         2.0000 | importance_drop | token_interp |    2.3408 | 0.8279 |      -1.3725 |      -0.1147 | OK       |
| mimi    |      0.1000 |         2.0000 | importance_drop | zero_fill    |    2.4170 | 0.8439 |      -1.2963 |      -0.0987 | OK       |
| mimi    |      0.1000 |         2.0000 | random_drop     | repeat_last  |    2.7082 | 0.8773 |      -1.0050 |      -0.0653 | OK       |
| mimi    |      0.1000 |         2.0000 | random_drop     | token_interp |    2.5025 | 0.8527 |      -1.2107 |      -0.0899 | OK       |
| mimi    |      0.1000 |         2.0000 | random_drop     | zero_fill    |    2.5959 | 0.8720 |      -1.1173 |      -0.0706 | OK       |
| mimi    |      0.1000 |         4.0000 | importance_drop | repeat_last  |    2.7855 | 0.8713 |      -0.9278 |      -0.0712 | OK       |
| mimi    |      0.1000 |         4.0000 | importance_drop | token_interp |    2.7181 | 0.8632 |      -0.9951 |      -0.0794 | OK       |
| mimi    |      0.1000 |         4.0000 | importance_drop | zero_fill    |    2.7829 | 0.8756 |      -0.9303 |      -0.0670 | OK       |
| mimi    |      0.1000 |         4.0000 | random_drop     | repeat_last  |    2.9496 | 0.8904 |      -0.7636 |      -0.0522 | OK       |
| mimi    |      0.1000 |         4.0000 | random_drop     | token_interp |    2.8282 | 0.8759 |      -0.8851 |      -0.0667 | OK       |
| mimi    |      0.1000 |         4.0000 | random_drop     | zero_fill    |    2.8754 | 0.8902 |      -0.8378 |      -0.0523 | OK       |
| mimi    |      0.1000 |         6.0000 | importance_drop | repeat_last  |    3.3710 | 0.9213 |      -0.3423 |      -0.0213 | OK       |
| mimi    |      0.1000 |         6.0000 | importance_drop | token_interp |    3.3188 | 0.9168 |      -0.3945 |      -0.0257 | OK       |
| mimi    |      0.1000 |         6.0000 | importance_drop | zero_fill    |    3.3550 | 0.9208 |      -0.3582 |      -0.0217 | OK       |
| mimi    |      0.1000 |         6.0000 | random_drop     | repeat_last  |    3.4529 | 0.9269 |      -0.2603 |      -0.0157 | OK       |
| mimi    |      0.1000 |         6.0000 | random_drop     | token_interp |    3.3837 | 0.9205 |      -0.3296 |      -0.0220 | OK       |
| mimi    |      0.1000 |         6.0000 | random_drop     | zero_fill    |    3.4085 | 0.9247 |      -0.3048 |      -0.0178 | OK       |

## GILBERT_ELLIOTT / rtp_20ms

| codec   |   loss_rate |   burst_length | drop_policy     | plc_method   |   pesq_nb |   stoi |   delta_pesq |   delta_stoi | status   |
|---------|-------------|----------------|-----------------|--------------|-----------|--------|--------------|--------------|----------|
| mimi    |      0.0300 |         2.0000 | importance_drop | repeat_last  |    3.4348 | 0.9261 |      -0.2784 |      -0.0165 | OK       |
| mimi    |      0.0300 |         2.0000 | importance_drop | token_interp |    3.3853 | 0.9212 |      -0.3280 |      -0.0214 | OK       |
| mimi    |      0.0300 |         2.0000 | importance_drop | zero_fill    |    3.4179 | 0.9254 |      -0.2954 |      -0.0171 | OK       |
| mimi    |      0.0300 |         2.0000 | random_drop     | repeat_last  |    3.5196 | 0.9314 |      -0.1936 |      -0.0112 | OK       |
| mimi    |      0.0300 |         2.0000 | random_drop     | token_interp |    3.4394 | 0.9245 |      -0.2738 |      -0.0180 | OK       |
| mimi    |      0.0300 |         2.0000 | random_drop     | zero_fill    |    3.4695 | 0.9294 |      -0.2437 |      -0.0132 | OK       |
| mimi    |      0.0300 |         4.0000 | importance_drop | repeat_last  |    3.4748 | 0.9290 |      -0.2385 |      -0.0136 | OK       |
| mimi    |      0.0300 |         4.0000 | importance_drop | token_interp |    3.4331 | 0.9251 |      -0.2801 |      -0.0174 | OK       |
| mimi    |      0.0300 |         4.0000 | importance_drop | zero_fill    |    3.4626 | 0.9285 |      -0.2507 |      -0.0140 | OK       |
| mimi    |      0.0300 |         4.0000 | random_drop     | repeat_last  |    3.5410 | 0.9329 |      -0.1722 |      -0.0097 | OK       |
| mimi    |      0.0300 |         4.0000 | random_drop     | token_interp |    3.4783 | 0.9276 |      -0.2350 |      -0.0150 | OK       |
| mimi    |      0.0300 |         4.0000 | random_drop     | zero_fill    |    3.5074 | 0.9317 |      -0.2058 |      -0.0109 | OK       |
| mimi    |      0.0300 |         6.0000 | importance_drop | repeat_last  |    3.6463 | 0.9384 |      -0.0669 |      -0.0042 | OK       |
| mimi    |      0.0300 |         6.0000 | importance_drop | token_interp |    3.6323 | 0.9379 |      -0.0809 |      -0.0047 | OK       |
| mimi    |      0.0300 |         6.0000 | importance_drop | zero_fill    |    3.6504 | 0.9386 |      -0.0629 |      -0.0039 | OK       |
| mimi    |      0.0300 |         6.0000 | random_drop     | repeat_last  |    3.6481 | 0.9391 |      -0.0651 |      -0.0035 | OK       |
| mimi    |      0.0300 |         6.0000 | random_drop     | token_interp |    3.6376 | 0.9383 |      -0.0756 |      -0.0042 | OK       |
| mimi    |      0.0300 |         6.0000 | random_drop     | zero_fill    |    3.6530 | 0.9391 |      -0.0602 |      -0.0034 | OK       |
| mimi    |      0.0500 |         2.0000 | importance_drop | repeat_last  |    3.1200 | 0.9020 |      -0.5932 |      -0.0406 | OK       |
| mimi    |      0.0500 |         2.0000 | importance_drop | token_interp |    3.0072 | 0.8921 |      -0.7060 |      -0.0504 | OK       |
| mimi    |      0.0500 |         2.0000 | importance_drop | zero_fill    |    3.0955 | 0.9016 |      -0.6178 |      -0.0410 | OK       |
| mimi    |      0.0500 |         2.0000 | random_drop     | repeat_last  |    3.2686 | 0.9150 |      -0.4446 |      -0.0275 | OK       |
| mimi    |      0.0500 |         2.0000 | random_drop     | token_interp |    3.1082 | 0.9002 |      -0.6050 |      -0.0424 | OK       |
| mimi    |      0.0500 |         2.0000 | random_drop     | zero_fill    |    3.1829 | 0.9115 |      -0.5303 |      -0.0310 | OK       |
| mimi    |      0.0500 |         4.0000 | importance_drop | repeat_last  |    3.3961 | 0.9235 |      -0.3171 |      -0.0191 | OK       |
| mimi    |      0.0500 |         4.0000 | importance_drop | token_interp |    3.3316 | 0.9184 |      -0.3816 |      -0.0241 | OK       |
| mimi    |      0.0500 |         4.0000 | importance_drop | zero_fill    |    3.3822 | 0.9230 |      -0.3310 |      -0.0196 | OK       |
| mimi    |      0.0500 |         4.0000 | random_drop     | repeat_last  |    3.4772 | 0.9288 |      -0.2360 |      -0.0137 | OK       |
| mimi    |      0.0500 |         4.0000 | random_drop     | token_interp |    3.3834 | 0.9216 |      -0.3298 |      -0.0209 | OK       |
| mimi    |      0.0500 |         4.0000 | random_drop     | zero_fill    |    3.4304 | 0.9269 |      -0.2828 |      -0.0157 | OK       |
| mimi    |      0.0500 |         6.0000 | importance_drop | repeat_last  |    3.4748 | 0.9290 |      -0.2385 |      -0.0136 | OK       |
| mimi    |      0.0500 |         6.0000 | importance_drop | token_interp |    3.4331 | 0.9251 |      -0.2801 |      -0.0174 | OK       |
| mimi    |      0.0500 |         6.0000 | importance_drop | zero_fill    |    3.4626 | 0.9285 |      -0.2507 |      -0.0140 | OK       |
| mimi    |      0.0500 |         6.0000 | random_drop     | repeat_last  |    3.5410 | 0.9329 |      -0.1722 |      -0.0097 | OK       |
| mimi    |      0.0500 |         6.0000 | random_drop     | token_interp |    3.4783 | 0.9276 |      -0.2350 |      -0.0150 | OK       |
| mimi    |      0.0500 |         6.0000 | random_drop     | zero_fill    |    3.5074 | 0.9317 |      -0.2058 |      -0.0109 | OK       |
| mimi    |      0.1000 |         2.0000 | importance_drop | repeat_last  |    2.4552 | 0.8424 |      -1.2580 |      -0.1002 | OK       |
| mimi    |      0.1000 |         2.0000 | importance_drop | token_interp |    2.3408 | 0.8279 |      -1.3725 |      -0.1147 | OK       |
| mimi    |      0.1000 |         2.0000 | importance_drop | zero_fill    |    2.4170 | 0.8439 |      -1.2963 |      -0.0987 | OK       |
| mimi    |      0.1000 |         2.0000 | random_drop     | repeat_last  |    2.7082 | 0.8773 |      -1.0050 |      -0.0653 | OK       |
| mimi    |      0.1000 |         2.0000 | random_drop     | token_interp |    2.5025 | 0.8527 |      -1.2107 |      -0.0899 | OK       |
| mimi    |      0.1000 |         2.0000 | random_drop     | zero_fill    |    2.5959 | 0.8720 |      -1.1173 |      -0.0706 | OK       |
| mimi    |      0.1000 |         4.0000 | importance_drop | repeat_last  |    2.7855 | 0.8713 |      -0.9278 |      -0.0712 | OK       |
| mimi    |      0.1000 |         4.0000 | importance_drop | token_interp |    2.7181 | 0.8632 |      -0.9951 |      -0.0794 | OK       |
| mimi    |      0.1000 |         4.0000 | importance_drop | zero_fill    |    2.7829 | 0.8756 |      -0.9303 |      -0.0670 | OK       |
| mimi    |      0.1000 |         4.0000 | random_drop     | repeat_last  |    2.9496 | 0.8904 |      -0.7636 |      -0.0522 | OK       |
| mimi    |      0.1000 |         4.0000 | random_drop     | token_interp |    2.8282 | 0.8759 |      -0.8851 |      -0.0667 | OK       |
| mimi    |      0.1000 |         4.0000 | random_drop     | zero_fill    |    2.8754 | 0.8902 |      -0.8378 |      -0.0523 | OK       |
| mimi    |      0.1000 |         6.0000 | importance_drop | repeat_last  |    3.3710 | 0.9213 |      -0.3423 |      -0.0213 | OK       |
| mimi    |      0.1000 |         6.0000 | importance_drop | token_interp |    3.3188 | 0.9168 |      -0.3945 |      -0.0257 | OK       |
| mimi    |      0.1000 |         6.0000 | importance_drop | zero_fill    |    3.3550 | 0.9208 |      -0.3582 |      -0.0217 | OK       |
| mimi    |      0.1000 |         6.0000 | random_drop     | repeat_last  |    3.4529 | 0.9269 |      -0.2603 |      -0.0157 | OK       |
| mimi    |      0.1000 |         6.0000 | random_drop     | token_interp |    3.3837 | 0.9205 |      -0.3296 |      -0.0220 | OK       |
| mimi    |      0.1000 |         6.0000 | random_drop     | zero_fill    |    3.4085 | 0.9247 |      -0.3048 |      -0.0178 | OK       |

## IID / codec_frame

| codec   |   loss_rate |   burst_length | drop_policy     | plc_method   |   pesq_nb |   stoi |   delta_pesq |   delta_stoi | status   |
|---------|-------------|----------------|-----------------|--------------|-----------|--------|--------------|--------------|----------|
| mimi    |      0.0100 |         0.0000 | importance_drop | repeat_last  |    3.5618 | 0.9349 |      -0.1515 |      -0.0076 | OK       |
| mimi    |      0.0100 |         0.0000 | importance_drop | token_interp |    3.5259 | 0.9313 |      -0.1874 |      -0.0112 | OK       |
| mimi    |      0.0100 |         0.0000 | importance_drop | zero_fill    |    3.5461 | 0.9343 |      -0.1672 |      -0.0083 | OK       |
| mimi    |      0.0100 |         0.0000 | random_drop     | repeat_last  |    3.6258 | 0.9387 |      -0.0874 |      -0.0038 | OK       |
| mimi    |      0.0100 |         0.0000 | random_drop     | token_interp |    3.5730 | 0.9343 |      -0.1403 |      -0.0083 | OK       |
| mimi    |      0.0100 |         0.0000 | random_drop     | zero_fill    |    3.5862 | 0.9378 |      -0.1270 |      -0.0047 | OK       |
| mimi    |      0.0300 |         0.0000 | importance_drop | repeat_last  |    3.0001 | 0.8962 |      -0.7132 |      -0.0464 | OK       |
| mimi    |      0.0300 |         0.0000 | importance_drop | token_interp |    2.8897 | 0.8857 |      -0.8236 |      -0.0569 | OK       |
| mimi    |      0.0300 |         0.0000 | importance_drop | zero_fill    |    2.9388 | 0.8947 |      -0.7744 |      -0.0479 | OK       |
| mimi    |      0.0300 |         0.0000 | random_drop     | repeat_last  |    3.2031 | 0.9184 |      -0.5101 |      -0.0242 | OK       |
| mimi    |      0.0300 |         0.0000 | random_drop     | token_interp |    3.0580 | 0.9019 |      -0.6552 |      -0.0407 | OK       |
| mimi    |      0.0300 |         0.0000 | random_drop     | zero_fill    |    3.0987 | 0.9140 |      -0.6145 |      -0.0286 | OK       |
| mimi    |      0.0500 |         0.0000 | importance_drop | repeat_last  |    2.5531 | 0.8555 |      -1.1601 |      -0.0870 | OK       |
| mimi    |      0.0500 |         0.0000 | importance_drop | token_interp |    2.4255 | 0.8364 |      -1.2878 |      -0.1061 | OK       |
| mimi    |      0.0500 |         0.0000 | importance_drop | zero_fill    |    2.4983 | 0.8536 |      -1.2150 |      -0.0889 | OK       |
| mimi    |      0.0500 |         0.0000 | random_drop     | repeat_last  |    2.8194 | 0.8930 |      -0.8938 |      -0.0495 | OK       |
| mimi    |      0.0500 |         0.0000 | random_drop     | token_interp |    2.6004 | 0.8633 |      -1.1128 |      -0.0792 | OK       |
| mimi    |      0.0500 |         0.0000 | random_drop     | zero_fill    |    2.6937 | 0.8858 |      -1.0195 |      -0.0567 | OK       |
| mimi    |      0.1000 |         0.0000 | importance_drop | repeat_last  |    2.1763 | 0.8153 |      -1.5369 |      -0.1273 | OK       |
| mimi    |      0.1000 |         0.0000 | importance_drop | token_interp |    2.0386 | 0.7857 |      -1.6747 |      -0.1569 | OK       |
| mimi    |      0.1000 |         0.0000 | importance_drop | zero_fill    |    2.1162 | 0.8122 |      -1.5971 |      -0.1303 | OK       |
| mimi    |      0.1000 |         0.0000 | random_drop     | repeat_last  |    2.5063 | 0.8682 |      -1.2069 |      -0.0744 | OK       |
| mimi    |      0.1000 |         0.0000 | random_drop     | token_interp |    2.2526 | 0.8224 |      -1.4607 |      -0.1201 | OK       |
| mimi    |      0.1000 |         0.0000 | random_drop     | zero_fill    |    2.3460 | 0.8562 |      -1.3672 |      -0.0863 | OK       |
| mimi    |      0.2000 |         0.0000 | importance_drop | repeat_last  |    1.7332 | 0.7225 |      -1.9800 |      -0.2201 | OK       |
| mimi    |      0.2000 |         0.0000 | importance_drop | token_interp |    1.6019 | 0.6741 |      -2.1114 |      -0.2684 | OK       |
| mimi    |      0.2000 |         0.0000 | importance_drop | zero_fill    |    1.6699 | 0.7243 |      -2.0433 |      -0.2183 | OK       |
| mimi    |      0.2000 |         0.0000 | random_drop     | repeat_last  |    1.9995 | 0.8033 |      -1.7137 |      -0.1392 | OK       |
| mimi    |      0.2000 |         0.0000 | random_drop     | token_interp |    1.7428 | 0.7293 |      -1.9705 |      -0.2133 | OK       |
| mimi    |      0.2000 |         0.0000 | random_drop     | zero_fill    |    1.8473 | 0.7923 |      -1.8660 |      -0.1503 | OK       |

## IID / rtp_20ms

| codec   |   loss_rate |   burst_length | drop_policy     | plc_method   |   pesq_nb |   stoi |   delta_pesq |   delta_stoi | status   |
|---------|-------------|----------------|-----------------|--------------|-----------|--------|--------------|--------------|----------|
| mimi    |      0.0100 |         0.0000 | importance_drop | repeat_last  |    3.5618 | 0.9349 |      -0.1515 |      -0.0076 | OK       |
| mimi    |      0.0100 |         0.0000 | importance_drop | token_interp |    3.5259 | 0.9313 |      -0.1874 |      -0.0112 | OK       |
| mimi    |      0.0100 |         0.0000 | importance_drop | zero_fill    |    3.5461 | 0.9343 |      -0.1672 |      -0.0083 | OK       |
| mimi    |      0.0100 |         0.0000 | random_drop     | repeat_last  |    3.6258 | 0.9387 |      -0.0874 |      -0.0038 | OK       |
| mimi    |      0.0100 |         0.0000 | random_drop     | token_interp |    3.5730 | 0.9343 |      -0.1403 |      -0.0083 | OK       |
| mimi    |      0.0100 |         0.0000 | random_drop     | zero_fill    |    3.5862 | 0.9378 |      -0.1270 |      -0.0047 | OK       |
| mimi    |      0.0300 |         0.0000 | importance_drop | repeat_last  |    3.0001 | 0.8962 |      -0.7132 |      -0.0464 | OK       |
| mimi    |      0.0300 |         0.0000 | importance_drop | token_interp |    2.8897 | 0.8857 |      -0.8236 |      -0.0569 | OK       |
| mimi    |      0.0300 |         0.0000 | importance_drop | zero_fill    |    2.9388 | 0.8947 |      -0.7744 |      -0.0479 | OK       |
| mimi    |      0.0300 |         0.0000 | random_drop     | repeat_last  |    3.2031 | 0.9184 |      -0.5101 |      -0.0242 | OK       |
| mimi    |      0.0300 |         0.0000 | random_drop     | token_interp |    3.0580 | 0.9019 |      -0.6552 |      -0.0407 | OK       |
| mimi    |      0.0300 |         0.0000 | random_drop     | zero_fill    |    3.0987 | 0.9140 |      -0.6145 |      -0.0286 | OK       |
| mimi    |      0.0500 |         0.0000 | importance_drop | repeat_last  |    2.5531 | 0.8555 |      -1.1601 |      -0.0870 | OK       |
| mimi    |      0.0500 |         0.0000 | importance_drop | token_interp |    2.4255 | 0.8364 |      -1.2878 |      -0.1061 | OK       |
| mimi    |      0.0500 |         0.0000 | importance_drop | zero_fill    |    2.4983 | 0.8536 |      -1.2150 |      -0.0889 | OK       |
| mimi    |      0.0500 |         0.0000 | random_drop     | repeat_last  |    2.8194 | 0.8930 |      -0.8938 |      -0.0495 | OK       |
| mimi    |      0.0500 |         0.0000 | random_drop     | token_interp |    2.6004 | 0.8633 |      -1.1128 |      -0.0792 | OK       |
| mimi    |      0.0500 |         0.0000 | random_drop     | zero_fill    |    2.6937 | 0.8858 |      -1.0195 |      -0.0567 | OK       |
| mimi    |      0.1000 |         0.0000 | importance_drop | repeat_last  |    2.1763 | 0.8153 |      -1.5369 |      -0.1273 | OK       |
| mimi    |      0.1000 |         0.0000 | importance_drop | token_interp |    2.0386 | 0.7857 |      -1.6747 |      -0.1569 | OK       |
| mimi    |      0.1000 |         0.0000 | importance_drop | zero_fill    |    2.1162 | 0.8122 |      -1.5971 |      -0.1303 | OK       |
| mimi    |      0.1000 |         0.0000 | random_drop     | repeat_last  |    2.5063 | 0.8682 |      -1.2069 |      -0.0744 | OK       |
| mimi    |      0.1000 |         0.0000 | random_drop     | token_interp |    2.2526 | 0.8224 |      -1.4607 |      -0.1201 | OK       |
| mimi    |      0.1000 |         0.0000 | random_drop     | zero_fill    |    2.3460 | 0.8562 |      -1.3672 |      -0.0863 | OK       |
| mimi    |      0.2000 |         0.0000 | importance_drop | repeat_last  |    1.7332 | 0.7225 |      -1.9800 |      -0.2201 | OK       |
| mimi    |      0.2000 |         0.0000 | importance_drop | token_interp |    1.6019 | 0.6741 |      -2.1114 |      -0.2684 | OK       |
| mimi    |      0.2000 |         0.0000 | importance_drop | zero_fill    |    1.6699 | 0.7243 |      -2.0433 |      -0.2183 | OK       |
| mimi    |      0.2000 |         0.0000 | random_drop     | repeat_last  |    1.9995 | 0.8033 |      -1.7137 |      -0.1392 | OK       |
| mimi    |      0.2000 |         0.0000 | random_drop     | token_interp |    1.7428 | 0.7293 |      -1.9705 |      -0.2133 | OK       |
| mimi    |      0.2000 |         0.0000 | random_drop     | zero_fill    |    1.8473 | 0.7923 |      -1.8660 |      -0.1503 | OK       |


---

# Importance-Drop Gain

Positive values mean importance-aware dropping outperforms random dropping.

| codec   | loss_model      | packetization   |   loss_rate |   pesq_gain_vs_random |   stoi_gain_vs_random |
|---------|-----------------|-----------------|-------------|-----------------------|-----------------------|
| mimi    | iid             | codec_frame     |      0.0100 |               -0.0504 |               -0.0034 |
| mimi    | iid             | rtp_20ms        |      0.0100 |               -0.0504 |               -0.0034 |
| mimi    | gilbert_elliott | codec_frame     |      0.0300 |               -0.0396 |               -0.0026 |
| mimi    | gilbert_elliott | rtp_20ms        |      0.0300 |               -0.0396 |               -0.0026 |
| mimi    | iid             | codec_frame     |      0.0300 |               -0.1771 |               -0.0192 |
| mimi    | iid             | rtp_20ms        |      0.0300 |               -0.1771 |               -0.0192 |
| mimi    | gilbert_elliott | codec_frame     |      0.0500 |               -0.0749 |               -0.0059 |
| mimi    | gilbert_elliott | rtp_20ms        |      0.0500 |               -0.0749 |               -0.0059 |
| mimi    | iid             | codec_frame     |      0.0500 |               -0.2122 |               -0.0322 |
| mimi    | iid             | rtp_20ms        |      0.0500 |               -0.2122 |               -0.0322 |
| mimi    | gilbert_elliott | codec_frame     |      0.1000 |               -0.1290 |               -0.0164 |
| mimi    | gilbert_elliott | rtp_20ms        |      0.1000 |               -0.1290 |               -0.0164 |
| mimi    | iid             | codec_frame     |      0.1000 |               -0.2580 |               -0.0446 |
| mimi    | iid             | rtp_20ms        |      0.1000 |               -0.2580 |               -0.0446 |
| mimi    | iid             | codec_frame     |      0.2000 |               -0.1948 |               -0.0680 |
| mimi    | iid             | rtp_20ms        |      0.2000 |               -0.1948 |               -0.0680 |
