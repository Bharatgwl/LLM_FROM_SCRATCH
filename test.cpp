// #include <bits/stdc++.h>
// using namespace std;
// int foo(int a)
// {
//     return a;
// }

// int main()
// {
//     // int num ;
//     // cout << "Enter a number: ";
//     // cin >> num;
//     // for (int i = 0; i < 32; i++)
//     // {
//     //     int n = pow(2, i);
//     //     if (n == num)
//     //     {
//     //         cout << "its a power of 2" << endl;
//     //         break;
//     //     }
//     // }
//     // if(num != 0 && (num & (num - 1)) == 0)
//     // {
//     //     cout << "its a power of 2" << endl;
//     // }
//     // else
//     // {
//     //     cout << "its not a power of 2" << endl;
//     // }
//     int arr[5] = {1, 2, 3, 4, 5};

//     for (int i = 0; i < 5; i++)
//     {
//         swap(arr[i], arr[5 - 1 - i]);
//     }
// }
#include <bits/stdc++.h>
using namespace std;
// void check(int arr1[], int arr2[], int n, int m)
// {

//     for (int i = 0; i < n; i++)
//     {
//         int element = arr1[i];
//         for (int j = 0; j < m; j++)
//         {
//             if (element == arr2[j])
//             {
//                 cout << element;
//                 arr2[j] = 515646;
//                 break;
//             }
//         }
//     }
// }
// int main()
// {
//     int arr1[3] = {1, 2, 3};
//     int arr2[2] = {3, 4};
//     check(arr1, arr2, 3, 2);
// }
// void  check(int n,int arr1[],int m,int arr2[]){
//     for(int i=0;i<n;i++){
//         int element = arr1[i];
//         for(int j=0;j<m;j++){
//             if(element<arr2[j]){
//                 break;
//             }
//             if(element==arr2[j]){
//                 cout<<element;
//                 arr2[j]=515646;
//                 break;

//             }
//         }
//     }
// }
// int main(){
//     int arr1[5]={1,2,3,4,4};
//     int arr2[2]={3,4};
//     check(5,arr1,2,arr2);
// }

char* reverse(char ch[], int n)
{
    int s = 0;
    int e = n - 1;
    while (s <= e)
    {
        swap(ch[s], ch[e]);
        s++;
        e--;
    }
    return ch;
}
int length(char name[])
{
    int count = 0;
    for (int i = 0; name[i] != '\0'; i++)
    {
        count++;
    }
    return count;
}
bool isequal(char original[], char ch[], int n)
{
    for (int i = 0; i < n; i++)
    {
        if (original[i] != ch[i])
        {
            return false;
        }
    }
    return true;
}
void palindrome(char ch[])
{
    int n = length(ch);

    char original[20];

    for (int i = 0; i < n; i++)
    {
        original[i] = ch[i];
    }
    original[n] = '\0';
    char* reverse_String = reverse(ch, n); // ye ch wali string ko reverse krke le aayega 
    
    if (isequal(original, reverse_String, n)) // ye is equal function check krega ki ch or original string equal h yaa nhi 
    {
        cout << original << " is a palindrome";
    }
    else
    {
        cout << original << " is not a palindrome";
    }
}

int main()
{
    char name[20];
    cout << "enter" << endl;
    cin >> name;
    palindrome(name);
}