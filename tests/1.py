void vecAdd(float* A_n,float* B_n,float* C_n,int n){
    for(int i=0;i<n;++i){
        C_n[i]=A_n[i]+B_n[i];
    }
}

int main(){
    vecAdd(A,B,C,N);
}

void vecAdd(float* A_n,float* B_n,float* C_n,int n){
    int size = n* sizeof(float);
    float *d_A *d_B, *d_C;
}