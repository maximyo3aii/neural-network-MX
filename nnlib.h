#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>

typedef struct {
    _Float16** sum;
    _Float16** activ;
    _Float16** bias;
    _Float16*** weight;
    _Float16** bias_gradient;      //stored in _Float16 because _Float1616 goes to inf or 0
    _Float16*** weight_gradient;   //----|
} neurons_components;

typedef struct {
    int hidden_layers_size;
    int total_layers_size;
    int* layer_structure;
    _Float16* bias_interval;    //interval and stores ony two components
    _Float16* weight_interval;  //----|
    _Float16* number_cap; //----------|
    int total_training_ex;
    int batch_size;
    _Float16 learning_rate;
    int precision;
    int gradient_cycle;
    int back_prop_cycle;
    int smart_training;
    float learning_rate_mod;
    int thread_no;
} nn_structure;

#define HIDDEN_ARG_S 2

typedef _Float16 (*func_16)(void*, void*, _Float16);

typedef struct {
    func_16 hidden_activ;
    func_16 output_activ;
    func_16 loss_function;
} neurons_modifiers;

typedef struct {
    int debug_mode;
} nn_extras;

typedef struct {
    neurons_components nc;
    nn_structure ns;
    neurons_modifiers nm;
    nn_extras ex;
} nn_base;

int DEBUG_MODE = 1;

int RUN_TIME_ERROR = 0;
int RUN_TIME_OUTPUT_ERROR_1 = 0 | (1 << 0);
int RUN_TIME_OUTPUT_ERROR_2 = 0 | (1 << 1);
int RUN_TIME_GRADIENT_ERROR_1 = 0 | (1 << 2);
int RUN_TIME_GRADIENT_ERROR_2 = 0 | (1 << 3);
int RUN_TIME_GRADIENT_ERROR_3 = 0 | (1 << 4);

#define NUM_OF_ERROR 5

int NUMBER_OF_THREADS = 0;

void check_error () {
    for(int error_id = 0; error_id < NUM_OF_ERROR; error_id++) {
        if(!((RUN_TIME_ERROR >> error_id) & 1))
            continue;
        printf("\033[0;31mERROR NO %d", error_id);
        if(DEBUG_MODE != 1) {
            printf("\033[0;0m\n");
            continue;
        }
        switch(error_id) {
            case 0:
                printf(" <> COMPUTE OUTPUT HIDDEN OPERATION HAS IND BEHAVIOUR\n");
                return;
            case 1:
                printf(" <> COMPUTE OUTPUT OUTPUT OPERATION HAS IND BEHAVIOUR\n");
                return;
            case 2:
                printf(" <> COMPUTE GRADIENT STORGE OF DERIVATIVE HAS IND VALUE\n");
                return;
            case 3:
                printf(" <> COMPUTE GRADIENT BIAS OPERATION HAS IND BEHAVIOUR\n");
                return;
            case 4:
                printf(" <> COMPUTE GRADIENT WEIGHT OPERATION HAS IND BEHAVIOUR\n");
                return;
        }
        printf("\033[0;0m");
    }
}

_Float16 cap_number (_Float16 number, nn_structure Ns) {
    if(number < Ns.number_cap[0]) return Ns.number_cap[0];
    if(number > Ns.number_cap[1]) return Ns.number_cap[1];
    if(isnan((float)number)) return 0.0f;
    return number;
}

_Float16 random_number (_Float16* interval, nn_structure* Ns) {
    int min = (int)interval[0] * Ns->precision;
    int max = (int)interval[1] * Ns->precision;
    float random;
    do {
        random = (float)(rand() % (max - min + 1) + min) / (float)Ns->precision;
    } while(random > -0.005 && random < 0.005);
    return cap_number((_Float16)random, *Ns);
}

void set_param (neurons_components* Nc, nn_structure* Ns) { //set the sized of the neuron components
    int total_layers = Ns->hidden_layers_size + 2;
    Ns->total_layers_size = total_layers;
    //NEURONS
    Nc->sum = (_Float16**)malloc((total_layers - 1) * sizeof(_Float16*));
    Nc->activ = (_Float16**)malloc(total_layers * sizeof(_Float16*));
    Nc->activ[0] = (_Float16*)malloc(Ns->layer_structure[0] * sizeof(_Float16));
    for(int l = 0; l < total_layers - 1; l++) {
        int layer_size = Ns->layer_structure[l + 1];
        Nc->activ[l + 1] = (_Float16*)malloc(layer_size * sizeof(_Float16));
        Nc->sum[l] = (_Float16*)malloc(layer_size * sizeof(_Float16));
    }
    //PARAMETERS and GRADIENTS
    Nc->bias = (_Float16**)malloc((total_layers - 1) * sizeof(_Float16*));
    Nc->weight = (_Float16***)malloc((total_layers - 1) * sizeof(_Float16**));

    Nc->bias_gradient = (_Float16**)malloc((total_layers - 1) * sizeof(_Float16*));
    Nc->weight_gradient = (_Float16***)malloc((total_layers - 1) * sizeof(_Float16**));
    int total_weights = 0;
    for(int l = 0; l < total_layers - 1; l++) {
        int reciver_layer_size = Ns->layer_structure[l + 1];
        int sender_layer_size = Ns->layer_structure[l];
        Nc->bias[l] = (_Float16*)malloc(reciver_layer_size * sizeof(_Float16));
        Nc->weight[l] = (_Float16**)malloc(reciver_layer_size * sizeof(_Float16*));
        Nc->bias_gradient[l] = (_Float16*)malloc(reciver_layer_size * sizeof(_Float16));
        Nc->weight_gradient[l] = (_Float16**)malloc(reciver_layer_size * sizeof(_Float16*));
        for(int rec = 0; rec < reciver_layer_size; rec++) {
            Nc->weight[l][rec] = (_Float16*)malloc(sender_layer_size * sizeof(_Float16));
            Nc->weight_gradient[l][rec] = (_Float16*)malloc(sender_layer_size * sizeof(_Float16));
            total_weights += 1;
        }
    }
    //network structure
    if(Ns->thread_no <= 0) {
        Ns->thread_no = 1;
    }
    //EXTRAS
    Ns->back_prop_cycle = 0;
    Ns->gradient_cycle = 0;
}

void assign_input (neurons_components* Nc, nn_structure Ns, _Float16* input) {
    for(int inp = 0; inp < Ns.layer_structure[0]; inp++) {
        Nc->activ[0][inp] = input[inp];
    }
}

void assign_input_arr (neurons_components* Nc, nn_structure Ns, _Float16 input[]) {
    for(int inp = 0; inp < Ns.layer_structure[0]; inp++) {
        Nc->activ[0][inp] = input[inp];
    }
}

void init_param (neurons_components* Nc, nn_structure Ns) {
    for(int l = 0; l < Ns.total_layers_size - 1; l++) {
        int reciver_layer_size = Ns.layer_structure[l + 1];
        int sender_layer_size = Ns.layer_structure[l];
        for(int rec = 0; rec < reciver_layer_size; rec++) {
            Nc->bias[l][rec] = random_number(Ns.bias_interval, &Ns);
            //printf("\n b : %f\n w : ",(float)Nc->bias[l][rec]);
            for(int snd = 0; snd < sender_layer_size; snd++) {
                Nc->weight[l][rec][snd] = random_number(Ns.weight_interval, &Ns);
                //printf("%f ", (float)Nc->weight[l][rec][snd]);
            }
        }
    }
}

typedef struct {
    neurons_components* Nc;
    nn_structure Ns;
    neurons_modifiers Nm;
    int sender_size;
    int reciver_size;
    int reciver_start_idx;
    int sender_start_idx;
    int sum_layer;
    int thread_id;
} compute_data;

void* compute_reciver_thread (void* arg) {
    compute_data* cd = arg;
    for(int rec = 0; rec < cd->reciver_size; rec++) {
        float sum = (float)cd->Nc->bias[cd->sum_layer][rec + cd->reciver_start_idx];
        for(int snd = 0; snd < cd->sender_size; snd++) {
            sum += (float)cd->Nc->activ[cd->sum_layer][snd + cd->sender_start_idx] * 
                (float)cd->Nc->weight[cd->sum_layer][rec + cd->reciver_start_idx][snd + cd->sender_start_idx];
        }
        cd->Nc->sum[cd->sum_layer][rec + cd->reciver_start_idx] = (_Float16)sum;
        int16_t* args = (int16_t*)malloc(2 * sizeof(int16_t));
        args[0] = cd->sum_layer;
        args[1] = rec + cd->reciver_start_idx;
        if(cd->sum_layer == cd->Ns.total_layers_size - 1)
            continue;   
        _Float16 act_res = cap_number(cd->Nm.hidden_activ(cd->Nc, args, (_Float16)sum), cd->Ns);
        if(isinf((float)act_res) || isnan((float)act_res)) {
            RUN_TIME_ERROR |= RUN_TIME_OUTPUT_ERROR_1;
            printf("err");
            return NULL;
        }
        cd->Nc->activ[cd->sum_layer + 1][rec + cd->reciver_start_idx] = act_res;
    }
}

void compute_output (neurons_components* Nc, nn_structure Ns, neurons_modifiers Nm) {
    pthread_t* thread_list = (pthread_t*)malloc(Ns.thread_no * sizeof(pthread_t));
    compute_data* thread_cd = (compute_data*)malloc(Ns.thread_no * sizeof(compute_data));
    int16_t* args = (int16_t*)malloc(HIDDEN_ARG_S * sizeof(int16_t));
    for(int l = 0; l < Ns.total_layers_size - 1; l++) {
        int reciver_layer_size = Ns.layer_structure[l + 1];
        int sender_layer_size = Ns.layer_structure[l];
        int rec_start_idx = 0;
        int snd_start_idx = 0;
        for(int thread_id = 0; thread_id < Ns.thread_no; thread_id++) {
            int reciver_size = (reciver_layer_size > sender_layer_size) ? (reciver_layer_size / Ns.thread_no) : reciver_layer_size;
            int sender_size = (reciver_layer_size > sender_layer_size) ? sender_layer_size : (sender_layer_size / Ns.thread_no);
            reciver_size += (reciver_layer_size > sender_layer_size && thread_id == 0) ? (reciver_layer_size % Ns.thread_no) : 0;
            sender_size += (reciver_layer_size > sender_layer_size && thread_id == 0) ? 0 : (sender_layer_size % Ns.thread_no);
            thread_cd[thread_id] = (compute_data) {.Nc = Nc, .Ns = Ns, .Nm = Nm, .sum_layer = l, .sender_size = sender_size, .reciver_size = reciver_size,
                                    .reciver_start_idx = rec_start_idx, .sender_start_idx = snd_start_idx, .thread_id = thread_id};
            pthread_create(&thread_list[thread_id], NULL, compute_reciver_thread, &thread_cd[thread_id]);
            rec_start_idx += (reciver_layer_size > sender_layer_size) ? reciver_size : 0;
            snd_start_idx += (reciver_layer_size > sender_layer_size) ? 0 : sender_size;
        }
        for(int thread_id = 0; thread_id < Ns.thread_no; thread_id++) {
            pthread_join(thread_list[thread_id], NULL);
        }
    }
    int out_s = Ns.layer_structure[Ns.total_layers_size -1];
    int out_layer_sum = Ns.total_layers_size - 2;
    args[0] = out_layer_sum;
    for(int rec = 0; rec < out_s; rec++) {
        args[1] = rec;
        _Float16 act_res = cap_number(Nm.output_activ(Nc, args, Nc->sum[out_layer_sum][rec]), Ns);
        if(isinf((float)act_res) || isnan((float)act_res)) {
            RUN_TIME_ERROR |= RUN_TIME_OUTPUT_ERROR_2;
            return;
        }
        Nc->activ[out_layer_sum + 1][rec] = act_res;
    }
}

float loss_deriv (neurons_components* Nc, int16_t* args, nn_structure Ns, neurons_modifiers Nm, _Float16 out_val) { //args[1] has the index of the out neuron
    int rec = args[1];
    _Float16 out_val_shifted = out_val + 0.01;
    float limit_1 = Nm.loss_function(Nc, args, out_val_shifted);
    float limit_2 = Nm.loss_function(Nc, args, out_val);
    return (limit_1 - limit_2) / 0.01f;
}

float activation_deriv (neurons_components* Nc, int16_t* args, nn_structure Ns, neurons_modifiers Nm, _Float16 sum_val) { //at args[0] it has the layer of the sum
    int layer_sum = args[0];
    _Float16 sum_shifted = sum_val + 0.01;
    float limit_1 = (layer_sum == Ns.total_layers_size - 2) ? (Nm.output_activ(Nc, args, sum_shifted)) : (Nm.hidden_activ(Nc, args, sum_shifted));
    float limit_2 = (layer_sum == Ns.total_layers_size - 2) ? (Nm.output_activ(Nc, args, sum_val)) : (Nm.hidden_activ(Nc, args, sum_val));
    return (limit_1 - limit_2) / 0.01f;
}

typedef struct {
    neurons_components* Nc;
    int16_t* args;
    nn_structure* Ns;
    neurons_modifiers Nm;
    int prev_reciver_size;
    int reciver_size;
    int sender_size;
    int reciver_idx;
    int sender_idx;
    int prev_idx;
    int activ_layer;
    int thread_id;
    float* storage1;
    float* storage2;
} compute_deriv_data;

void* compute_first_gradient_thread (void* arg) {
    compute_deriv_data* cdd = arg;
    for(int rec = 0; rec < cdd->reciver_size; rec++) {
        if(cdd->activ_layer == cdd->Ns->total_layers_size - 1) {
            cdd->args[1] = rec + cdd->reciver_idx;
            float gradient = loss_deriv(cdd->Nc, cdd->args, *cdd->Ns, cdd->Nm, cdd->Nc->activ[cdd->activ_layer][rec + cdd->reciver_idx]);
            cdd->storage1[rec + cdd->reciver_idx] = cap_number((_Float16)gradient, *cdd->Ns);
        }
        else {
            float gradient = 0.0f;
            cdd->args[0] = cdd->activ_layer;
            for(int prev = 0; prev < cdd->prev_reciver_size; prev++) {
                cdd->args[1] = prev + cdd->prev_idx;
                gradient += cdd->storage2[prev + cdd->prev_idx] * activation_deriv(cdd->Nc, cdd->args, *cdd->Ns, cdd->Nm, cdd->Nc->sum[cdd->activ_layer][prev + cdd->prev_idx]) *
                            (float)cdd->Nc->weight[cdd->activ_layer][prev ][rec + cdd->reciver_idx];
            }
            cdd->storage1[rec + cdd->reciver_idx] += cap_number((_Float16)gradient, *cdd->Ns);
        }
    }
}

void* compute_second_gradient_thread (void* arg) {
    compute_deriv_data* cdd = arg;
    for(int rec = 0; rec < cdd->reciver_size; rec++) {
        cdd->args[0] = cdd->activ_layer - 1;
        cdd->args[1] = rec + cdd->reciver_idx;
        if(isnan(cdd->storage1[rec + cdd->reciver_idx]) || isinf(cdd->storage1[rec + cdd->reciver_idx])) {
            RUN_TIME_ERROR |= RUN_TIME_GRADIENT_ERROR_1;
            return NULL;
        }
        float bias_mod = cdd->storage1[rec + cdd->reciver_idx] * activation_deriv(cdd->Nc, cdd->args, *cdd->Ns, cdd->Nm, cdd->Nc->sum[cdd->activ_layer - 1][rec + cdd->reciver_idx]);
        _Float16 bias_gradient_val = cap_number((_Float16)bias_mod, *cdd->Ns);
        if(isnan((float)bias_gradient_val) || isinf((float)bias_gradient_val)) {
            RUN_TIME_ERROR |= RUN_TIME_GRADIENT_ERROR_2;
            return NULL;
        }
        if(cdd->Ns->gradient_cycle == 0) cdd->Nc->bias_gradient[cdd->activ_layer - 1][rec + cdd->reciver_idx] = 0.0f;
        cdd->Nc->bias_gradient[cdd->activ_layer - 1][rec + cdd->reciver_idx] += bias_gradient_val;
        for(int snd = 0; snd < cdd->sender_size; snd++) {
            float weight_mod = bias_mod * cdd->Nc->activ[cdd->activ_layer - 1][snd + cdd->sender_idx];
            _Float16 weight_gradient_val = cap_number((_Float16)weight_mod, *cdd->Ns);
            if(isnan((float)weight_gradient_val) || isinf((float)weight_gradient_val)) {
                RUN_TIME_ERROR |= RUN_TIME_GRADIENT_ERROR_3;
                return NULL;
            }
            if(cdd->Ns->gradient_cycle == 0) cdd->Nc->weight_gradient[cdd->activ_layer - 1][rec + cdd->reciver_idx][snd + cdd->sender_idx] = 0.0f;
            cdd->Nc->weight_gradient[cdd->activ_layer - 1][rec + cdd->reciver_idx][snd + cdd->sender_idx] += weight_gradient_val;
        }
    }
}

void compute_gradients (neurons_components* Nc, nn_structure* Ns, neurons_modifiers Nm) {
    float* storage_1;
    float* storage_2;
    int16_t* info_arg = (int16_t*)malloc(3 * sizeof(int16_t));
    pthread_t* thread_list = (pthread_t*)malloc(Ns->thread_no * sizeof(pthread_t));
    compute_deriv_data* thread_cdd = (compute_deriv_data*)malloc(Ns->thread_no * sizeof(compute_data));
    for(int l = Ns->total_layers_size - 1; l > 0; l--) {
        int sender_layer_size = Ns->layer_structure[l - 1];
        int reciver_layer_size = Ns->layer_structure[l];
        int storage_2_size = (l != Ns->total_layers_size - 1) ? Ns->layer_structure[l + 1] : 0;
        if(l != Ns->total_layers_size - 1)
            storage_2 = storage_1;
        storage_1 = (float*)calloc(reciver_layer_size, sizeof(float));
        int rec_idx = 0;
        int prev_idx = 0;
        for(int thread_id = 0; thread_id < Ns->thread_no; thread_id++) {
            int reciver_size;
            int prev_size;
            if(reciver_layer_size > storage_2_size) {
                reciver_size = reciver_layer_size / Ns->thread_no;
                if(thread_id == 0) reciver_size += reciver_layer_size % Ns->thread_no;
                prev_size = storage_2_size;
            }
            else {
                prev_size = storage_2_size / Ns->thread_no;
                if(thread_id == 0) prev_size += storage_2_size % Ns->thread_no;
                reciver_size = reciver_layer_size;
            }
            thread_cdd[thread_id] = (compute_deriv_data) {.Nc = Nc, .args = info_arg, .Ns = Ns, .Nm = Nm,
                                    .prev_reciver_size = prev_size, .reciver_size = reciver_size, .reciver_idx = rec_idx, .prev_idx = prev_idx,
                                    .activ_layer = l, .thread_id = thread_id, .storage1 = storage_1, .storage2 = storage_2};
            pthread_create(&thread_list[thread_id], NULL, compute_first_gradient_thread, &thread_cdd[thread_id]);
            if(reciver_layer_size > storage_2_size) rec_idx += reciver_size;
            else prev_idx += prev_size;
        }
        for(int thread_id = 0; thread_id < Ns->thread_no; thread_id++) {
            pthread_join(thread_list[thread_id], NULL);
        }
        rec_idx = 0;
        int snd_idx = 0;
        for(int thread_id = 0; thread_id < Ns->thread_no; thread_id++) {
            int reciver_size;
            int sender_size;
            if(reciver_layer_size > sender_layer_size) {
                reciver_size = reciver_layer_size / Ns->thread_no;
                if(thread_id == 0) reciver_size += reciver_layer_size % Ns->thread_no;
                sender_size = sender_layer_size;
            }
            else {
                sender_size = sender_layer_size / Ns->thread_no;
                if(thread_id == 0) sender_size += sender_layer_size % Ns->thread_no;
                reciver_size = reciver_layer_size;
            }
            thread_cdd[thread_id] = (compute_deriv_data) {.Nc = Nc, .args = info_arg, .Ns = Ns, .Nm = Nm,
                                    .sender_size = sender_size, .reciver_size = reciver_size, .reciver_idx = rec_idx, .sender_idx = snd_idx,
                                    .activ_layer = l, .thread_id = thread_id, .storage1 = storage_1, .storage2 = storage_2};
            pthread_create(&thread_list[thread_id], NULL, compute_second_gradient_thread, &thread_cdd[thread_id]);
            if(reciver_layer_size > sender_layer_size) rec_idx += reciver_size;
            else snd_idx += sender_size;
        }
        for(int thread_id = 0; thread_id < Ns->thread_no; thread_id++) {
            pthread_join(thread_list[thread_id], NULL);
        }
    }
    Ns->gradient_cycle ++;
    free(storage_1);
    free(storage_2);
}

void update_parameters (neurons_components* Nc, nn_structure* Ns) {
    Ns->gradient_cycle = 0;
    Ns->back_prop_cycle ++;
    float learning_rate = (float)Ns->learning_rate;
    if(Ns->smart_training == 1) learning_rate = (float)Ns->learning_rate * expf(-Ns->back_prop_cycle * Ns->learning_rate_mod);
    for(int l = 0; l < Ns->total_layers_size - 1; l++) {
        int reciver_layer_size = Ns->layer_structure[l + 1];
        int sender_layer_size = Ns->layer_structure[l];
        for(int rec = 0; rec < reciver_layer_size; rec++) {
            float bias_grad = learning_rate * (float)Nc->bias_gradient[l][rec] / (float)Ns->batch_size;
            Nc->bias[l][rec] -= cap_number((_Float16)bias_grad, *Ns);
            for(int snd = 0; snd < sender_layer_size; snd++) {
                float weight_grad = learning_rate * (float)Nc->weight_gradient[l][rec][snd] / (float)Ns->batch_size;
                Nc->weight[l][rec][snd] -= cap_number((_Float16)weight_grad, *Ns);
            }
        }
    }
}