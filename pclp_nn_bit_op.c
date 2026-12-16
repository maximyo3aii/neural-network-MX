#include "nnlib.h"

#define OUTPUT_NEURONS 2
#define INPUT_SIZE 3
#define LEARNING_RATE 0.75
#define LEARNING_RATE_MOD 0.0005

int HIDDEN_LAYERS;

_Float16 hidden_act (void* arg1, void* arg2, _Float16 sum_val) {
    neurons_components* nc = arg1;
    int16_t* args = arg2;
    int sum_layer = args[0]; 
    int neuron_idx = args[1];
    float act_res = tanhf((float)sum_val);
    return (_Float16)act_res;
}

_Float16 output_act (void* arg1, void* arg2, _Float16 sum_val) {
    neurons_components* nc = arg1;
    int16_t* args = arg2;
    int sum_layer = args[0]; 
    int neuron_idx = args[1];
    float exp_sum = 0.0f;
    for(int out = 0; out < OUTPUT_NEURONS; out++) {
        if(out == neuron_idx) {
            exp_sum += expf((float)sum_val);
            continue;
        }
        exp_sum += expf((float)nc->sum[sum_layer][out]);
    }
    float act_res = expf((float)sum_val) / exp_sum;
    return (_Float16)act_res;
}

_Float16 expected_out[OUTPUT_NEURONS];

_Float16 compute_loss (void* arg1, void* arg2, _Float16 out_val) {
    neurons_components* Nc = arg1;
    int16_t* args = arg2;
    int reciver = args[1];
    float loss = (out_val - expected_out[reciver]);
    return (_Float16)(loss * loss);
}


int EPOCHS;

int main () {
    printf("enter how mny hidden layers you want (x >= 0): ");
    scanf("%d", &HIDDEN_LAYERS);
    if(HIDDEN_LAYERS != 0)
        printf("enter for each layer the neuron count.\n");
    else 
        printf("you selected no hidden layers.\n");
    int* hidden_size = (int*)malloc((HIDDEN_LAYERS + 2) * sizeof(int));
    hidden_size[0] = INPUT_SIZE; hidden_size[1 + HIDDEN_LAYERS] = OUTPUT_NEURONS;
    for(int i = 0; i < HIDDEN_LAYERS; i++) {
        printf("layer %d : ", i);
        scanf("%d", &hidden_size[i + 1]);
    }
    printf("enter the epoch number : ");
    scanf("%d", &EPOCHS);
    neurons_components nc;
    _Float16* para_int = (_Float16*)malloc(2 * sizeof(_Float16));
    para_int[0] = -1.0f; para_int[1] = 1.0f;
    _Float16* max_val = (_Float16*)malloc(2 * sizeof(_Float16));
    max_val[0] = -1000.0f; max_val[1] = 1000.0f;
    
    nn_structure ns = {.batch_size = 14, .total_training_ex = 14, .learning_rate = LEARNING_RATE,
        .hidden_layers_size = HIDDEN_LAYERS, .layer_structure = hidden_size,
        .bias_interval = para_int, .weight_interval = para_int, .number_cap = max_val,
        .precision = 100, .smart_training = 1, .learning_rate_mod = LEARNING_RATE_MOD,
        .thread_no = 1};
    
    neurons_modifiers nm = {.hidden_activ = hidden_act, .output_activ = output_act, .loss_function = compute_loss};
    
    neurons_components trained_nc;

    srand(time(NULL));
    set_param(&nc,&ns);
    init_param(&nc,ns);
    _Float16 inp_arr [INPUT_SIZE];
    float loss = 1000.0f;
    for(int epoch = 0; epoch < EPOCHS; epoch++) {
        printf("epoch %d: ",epoch);
        float cur_loss = 0.0f;
        for(int batch_id = 0; batch_id < ns.batch_size; batch_id++) {
            inp_arr[0] = (batch_id % 4 <= 1) ? 0 : 1;
            inp_arr[1] = (batch_id % 2) ? 1 : 0;
            int operation = batch_id / 4; //operation is 0 -> & 1 -> | 2 -> ^ 3 -> ~
            inp_arr[2] = operation;
            assign_input_arr(&nc, ns, inp_arr);
            int res;
            switch(operation) { //fix the loop itmake wrong res
                case 0:
                    res = (int)inp_arr[0] & (int)inp_arr[1];
                    break;
                case 1:
                    res = (int)inp_arr[0] | (int)inp_arr[1];
                    break;
                case 2:
                    res = (int)inp_arr[0] ^ (int)inp_arr[1];
                    break;
                case 3:
                    inp_arr[0] = batch_id - 12;
                    res = (inp_arr[0] == 0) ? 1 : 0;
                    break;
            }
            switch(res) {
                case 0:
                    expected_out[0] = 1;
                    expected_out[1] = 0;
                    break;
                case 1:
                    expected_out[0] = 0;
                    expected_out[1] = 1;
                    break;
            }
            compute_output(&nc, ns, nm);
            for(int out = 0; out < OUTPUT_NEURONS; out++) {
                int16_t* args = (int16_t*)malloc(4 * sizeof(int16_t));
                args[1] = out; 
                cur_loss += (float)compute_loss(&nc, args, nc.activ[HIDDEN_LAYERS + 1][out]);
            }
            compute_gradients(&nc, &ns, nm);
        }
        cur_loss /= ns.batch_size;
        printf(" loss : %f", cur_loss);
        if(cur_loss < loss) {
            printf(" param updated");
            trained_nc = nc;
            loss = cur_loss;
        }
        printf("\n");
        update_parameters(&nc, &ns);
        check_error();
    }
    for(int train_ex = 0; train_ex < ns.total_training_ex; train_ex++) {
        inp_arr[0] = (train_ex % 4 <= 1) ? 0 : 1;
        inp_arr[1] = (train_ex % 2) ? 1 : 0;
        int operation = train_ex / 4; //operation is 0 -> & 1 -> | 2 -> ^ 3 -> ~
        inp_arr[2] = operation;
        assign_input(&trained_nc, ns, inp_arr);
        compute_output(&trained_nc, ns, nm);
        int res_idx = 0;
        for(int out = 1; out < OUTPUT_NEURONS; out++) {
            if(trained_nc.activ[HIDDEN_LAYERS + 1][out] > trained_nc.activ[HIDDEN_LAYERS + 1][res_idx]) {
                res_idx = out;
            }
        }
        int res;
        switch(operation) { //fix the loop itmake wrong res
            case 0:
                res = (int)inp_arr[0] & (int)inp_arr[1];
                break;
            case 1:
                res = (int)inp_arr[0] | (int)inp_arr[1];
                break;
            case 2:
                res = (int)inp_arr[0] ^ (int)inp_arr[1];
                break;
            case 3:
                inp_arr[0] = train_ex - 12;
                res = (inp_arr[0] == 0) ? 1 : 0;
                break;
        }
        printf("resoult of operation ");
        if(res == res_idx) printf("\033[0;92m");
        else printf("\033[0;91m");
        switch(operation) {
            case 0:
                printf("%d & %d is %d", (int)inp_arr[0], (int)inp_arr[1], res_idx);
                break;
            case 1:
                printf("%d | %d is %d", (int)inp_arr[0], (int)inp_arr[1], res_idx);
                break;
            case 2:
                printf("%d ^ %d is %d", (int)inp_arr[0], (int)inp_arr[1], res_idx);
                break;
            case 3:
                printf("~%d is %d", (int)inp_arr[0], res_idx);
                break;
        }
        printf("\033[0;0m");
        printf(" <> confidence %f\n", (float)trained_nc.activ[HIDDEN_LAYERS + 1][res_idx]);
    }
}