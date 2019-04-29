The code shown in this tutorial can be found [here](https://github.com/wearelumenai/getswgonum/wiki/Machine-Learning,-Test-Driven-Development-and-Go-language).

Most data scientists works with Python. Well known machine learning libraries allows them to solve many real world problems. Our company is no exception.

As  a computer scientist, I work with many languages, one of them is Go ([https://tour.golang.org/](https://tour.golang.org/)). This language has good qualities : it is easy to write or read (not as easy as Python but much easier than C or C++ for instance), it compiles to native libraries and executables with high performance and offers a good parallel programming paradigm.

This article is an introduction to go programming for data scientists. We will use some mathematical libraries, one of them is Gonum ([https://github.com/gonum/gonum](https://github.com/gonum/gonum)). This excellent library provides linear algebra, statistics and a lot more. In Go, the central repository of all libraries is Github.

Go is a statically and strongly typed language, which can seem burdensome, especially to data scientists used to code with Python. But this allows the go compiler to produce highly optimized native code.

# Zachary karate club
This is a well known dataset that describes a graph which nodes are members and edges indicate that members are friends. We will try to find communities of members using spectral clustering. I like this example because we will see how to manipulate matrices in Go as well as a Kmeans implementation.

Refer to [http://konect.cc/networks/ucidata-zachary/](http://konect.cc/networks/ucidata-zachary/) and [https://en.wikipedia.org/wiki/Zachary's_karate_club](https://en.wikipedia.org/wiki/Zachary%27s_karate_club) for more information on this dataset and its history.

# Test Driven Development
We are really attached to produce good quality software. One way to achieve this is to do TDD : Test Driven Development. It's a very simple concept : each feature of a program is written in short cycles composed of 3 steps :
1. Write a test
1. Write production code that fulfill the test
1. Refactor the code

Using TDD allows to produce fully tested software as well as readable and reusable code. We will use this method to build our program. If you don't already use it, I hope I will convince you to give it a try for your own developments.

More information on TDD here : [http://butunclebob.com/ArticleS.UncleBob.TheThreeRulesOfTdd](http://butunclebob.com/ArticleS.UncleBob.TheThreeRulesOfTdd)

All the code is available on Github : [https://github.com/wearelumenai/getswgonum](https://github.com/wearelumenai/getswgonum)

# Load the dataset in a matrix
The dataset is given in the `karate.csv` file. We want to load it in a matrix type. Let us begin by writing our first test (1<sup>st</sup> step of TDD), in the file `spectral_test.go`*

```go
func Test_LoadAdjacency(t *testing.T) {
	A, err := LoadAdjacency("./karate.csv")
	if err != nil {
		t.Error("unexpected error", err)
		return
	}
	rows, cols := A.Dims()
	if rows != 34 || cols != 34 {
		t.Error("dimension error")
	}
	if w := A.At(0, 11); w != 1. {
		t.Error("expected 1 got", w)
	}
	if w := A.At(0, 29); w != 0. {
		t.Error("expected 0 got", w)
	}
}
```
We first load the data in a matrix and then we test if it is correct by testing well known facts : 
1. there must be 34 members
2. member 0 is a friend of member 11
3. member 0 is not a friend of member 29

<sup>* Actually TDD requires that the test must be the smallest that fails. This is not the case here but I had to deal with the readability of the text.</sup>

Of course, this test will fail because we have not provided an implementation for the function `LoadAdjacency`.

We will write the production code in the file `spectral.go` (2<sup>nd</sup> step of TDD cycle) :

```go
func LoadAdjacency(path string) (mat.Symmetric, error) {
	file, err := os.Open(path)
	if err == nil {
		edges, err := csv.NewReader(file).ReadAll()
		A := mat.NewSymDense(34, nil)
		for _, edge := range edges {
			start, _ := strconv.Atoi(edge[0])
			end, _ := strconv.Atoi(edge[1])
			A.SetSym(start-1, end-1, 1.)
		}
		return A, err
	}
	return nil, err
}
```

In this code, we use the Gonum library to build a matrix of type Symmetric. Now we run the test using the `go test` command and see that it passes : 
```bash
$ go test -v
=== RUN   Test_LoadAdjacency
--- PASS: Test_LoadAdjacency (0.00s)
PASS
ok      getswgonum      0.005s
```
Testing with Go is really easy, it has been included since the early conception of the language.

We would want our program to be more readable. Let us split the `LoadAdjacency` in two separate functions. This is called refactoring (the 3<sup>rd</sup> and last step of the TDD cycle) : 
```go
func LoadAdjacency(path string) (mat.Symmetric, error) {
	file, err := os.Open(path)
	if err == nil {
		edges, err := csv.NewReader(file).ReadAll()
		return CreateSymmetricMatrix(edges), err
	}
	return nil, err
}

func CreateSymmetricMatrix(edges [][]string) mat.Symmetric {
	A := mat.NewSymDense(34, nil)
	for _, edge := range edges {
		start, _ := strconv.Atoi(edge[0])
		end, _ := strconv.Atoi(edge[1])
		A.SetSym(start-1, end-1, 1.)
	}
	return A
}
```
We also want our code to be generic and to be able to load any adjacency matrix : we need to get rid of the magic number 34 and allow the matrix to grow as necessary. Thus we refactor a bit more : 
```go
func CreateSymmetricMatrix(edges [][]string) mat.Symmetric {
	A := mat.NewSymDense(2, nil)
	for _, edge := range edges {
		start, _ := strconv.Atoi(edge[0])
		end, _ := strconv.Atoi(edge[1])
		A = growIfNecessary(A, start, end)
		A.SetSym(start-1, end-1, 1.)
	}
	return A
}

func growIfNecessary(A *mat.SymDense, start int, end int) *mat.SymDense {
	if n := A.Symmetric(); start > n || end > n {
		if start > end {
			A = A.GrowSym(start - n).(*mat.SymDense)
		} else {
			A = A.GrowSym(end - n).(*mat.SymDense)
		}
	}
	return A
}
```
Let's verify that the refactoring did not introduce any regression, that is our test still passes : 
```bash
$ go test -v
=== RUN   Test_LoadAdjacency
--- PASS: Test_LoadAdjacency (0.00s)
PASS
ok      getswgonum      0.005s
```
Yes ! We have completed our first TDD cycle !

# Compute the Laplacian Matrix
The Laplacian is given by **L = D - A** where **A** is the adjacency matrix and **D** is a diagonal matrix which values are the node degrees. We will proceed with two TDD cycle :
1. Compute the **D** matrix
1. Compute the **L** matrix

## The **D** matrix
First we write a test in `spectral_test.go` : 
```go
func Test_GetDegrees(t *testing.T) {
	A, _ := LoadAdjacency("./karate.csv")
	D := GetDegrees(A)
	if d := D.At(0, 0); d != 16 {
		t.Error("expected 6 got", d)
	}
}
```
Here we reuse the LoadAdjacency function and introduce the GetDegrees function (which is not yet implemented). Then we test that member 0 has a degree of 16.

Then we write the implementation code in the file `spectral.go` : 
```go
func GetDegrees(A mat.Symmetric) mat.Diagonal {
	n := A.Symmetric()
	diag := make([]float64, n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			diag[i] += A.At(i, j)
		}
	}
	return mat.NewDiagDense(n, diag)
}
```
We have used the Gonum library to build a matrix of type Diagonal. Our tests now pass : 
```bash
$ go test -v
=== RUN   Test_LoadAdjacency
--- PASS: Test_LoadAdjacency (0.00s)
=== RUN   Test_GetDegrees
--- PASS: Test_GetDegrees (0.00s)
PASS
ok      getswgonum      0.005s
```

## The **L** matrix
First write a test : 
```go
func Test_GetLaplacian(t *testing.T) {
	A, _ := LoadAdjacency("./karate.csv")
	L := GetLaplacian(A)

	if w := L.At(0, 11); w != 1. {
		t.Error("expected 1 got", w)
	}
	if d := L.At(0, 0); d != -16 {
		t.Error("expected 12 got", d)
	}
}
```
Then the production code : 
```go
func GetLaplacian(A mat.Symmetric) mat.Symmetric {
	n := A.Symmetric()
	L := mat.NewSymDense(n, nil)
	L.CopySym(A)
	D := GetDegrees(A)
	for i := 0; i < n; i++ {
		l := L.At(i, i) - D.At(i, i)
		L.SetSym(i, i, l)
	}
	return L
}
```
The `GetLaplacian` function reuses the `GetDegrees` function.

Our tests still pass : 
```bash
$ go test -v
=== RUN   Test_LoadAdjacency
--- PASS: Test_LoadAdjacency (0.00s)
=== RUN   Test_GetDegrees
--- PASS: Test_GetDegrees (0.00s)
=== RUN   Test_GetLaplacian
--- PASS: Test_GetLaplacian (0.00s)
PASS
ok      getswgonum      0.005s
```

# Eigen vectors decomposition
We want to run a clustering algorithm ; for this we need a vector space. Thus we will not work on the laplacian matrix but on its eigen vectors. We need the `k` eigen vectors corresponding to the smallest eigen values except the first (which value is equal to zero and vector has all components equal).

Let's write the test : 
```go
func Test_GetSmallEigenVectors(t *testing.T) {
	A, _ := LoadAdjacency("./karate.csv")
	L := GetLaplacian(A)
	E := GetSmallestEigenVectors(L, 4)
	rows, cols := E.Dims()
	if rows != 34 {
		t.Error("expected n rows got", rows)
	}
	if cols != 4 {
		t.Error("expected 2 rows got", cols)
	}
	for i := 0; i<4; i++ {
		eigen := mat.NewDense(34, 1, mat.Col(nil, i, E))
		norm := mat.Norm(eigen, 2)
		if norm < .99999 || norm > 1.00001 {
			t.Error("eigen vectors should have norm 1")
		}
	}
}
```
In this test we first check that the result has 34 rows (the number of members) and 4 columns (the number of dimension we want for clustering). Then we verify that eigen vectors have norm 1.

Now we write the implementation :
```go
func GetSmallestEigenVectors(L mat.Symmetric, k int) mat.Matrix {
	n := L.Symmetric()
	decomposition := mat.EigenSym{}
	decomposition.Factorize(L, true)
	E := mat.NewDense(n, n, nil)
	decomposition.VectorsTo(E)
	return E.Slice(0, n, n-k-1, n-1)
}
```
This is really easy thanks to Gonum !

Tests pass : 
```bash
$ go test -v
=== RUN   Test_LoadAdjacency
--- PASS: Test_LoadAdjacency (0.00s)
=== RUN   Test_GetDegrees
--- PASS: Test_GetDegrees (0.00s)
=== RUN   Test_GetLaplacian
--- PASS: Test_GetLaplacian (0.00s)
=== RUN   Test_GetSmallEigenVectors
--- PASS: Test_GetSmallEigenVectors (0.00s)
PASS
ok      getswgonum      0.005s
```

It's time for the 3<sup>rd</sup> TDD step : refactoring. Now I want to refactor my test to make it more clear to the reader : 
```go
func Test_GetSmallEigenVectors(t *testing.T) {
	A, _ := LoadAdjacency("./karate.csv")
	L := GetLaplacian(A)
	E := GetSmallestEigenVectors(L, 4)
	rows, cols := E.Dims()
	if rows != 34 {
		t.Error("expected n rows got", rows)
	}
	if cols != 4 {
		t.Error("expected 2 rows got", cols)
	}
	for i := 0; i<4; i++ {
		AssertEigenVectorNorm(E, i, t)
	}
}

func AssertEigenVectorNorm(E mat.Matrix, i int, t *testing.T) {
	eigen := mat.NewDense(34, 1, mat.Col(nil, i, E))
	norm := mat.Norm(eigen, 2)
	if norm < .99999 || norm > 1.00001 {
		t.Error("eigen vectors should have norm 1")
	}
}
```
# Now the Kmeans
Now we write our last test :
```go
func Test_KMeans(t *testing.T) {
	A, _ := LoadAdjacency("./karate.csv")
	L := GetLaplacian(A)
	E := GetSmallestEigenVectors(L, 2)
	labels, _ := KMeans(E, 2, 10)
	
	l00 := labels[0]
	l33 := labels[33]

	if l00 == l33 {
		t.Error("1 and 34 should not be in the same community")
	}
	if labels[2] != l00 {
		t.Error("1 and 2 should be in the same community")
	}
	if labels[32] != l33 {
		t.Error("33 and 34 should be in the same community")
	}
}
```
We have introduced the last function to be implemented : `KMeans`, it takes the eigen decomposition result matrix. Then we test the following facts (that are well known - see the documentations linked above) :
1. member 0 and member 33 are not in the same community
1. member 2 is in the same community as member 1
1. member 32 is in the same community as member 33

Here is the production code : 
```go
func KMeans(E mat.Matrix, k int, iter int) ([]int, error) {
	rows, _ := E.Dims()
	rawData := make([][]float64, rows)
	for i := 0; i < rows; i++ {
		rawData[i] = mat.Row(nil, i, E)
	}
	return kmeans.Kmeans(rawData, k, kmeans.EuclideanDistance, iter)
}
```
Here we have used this library : [https://github.com/bugra/kmeans](https://github.com/bugra/kmeans). We have chosen it because it is well tested and we love that : it is a guaranty of quality.

All tests pass : 
```bash
$ go test -v
=== RUN   Test_LoadAdjacency
--- PASS: Test_LoadAdjacency (0.00s)
=== RUN   Test_GetDegrees
--- PASS: Test_GetDegrees (0.00s)
=== RUN   Test_GetLaplacian
--- PASS: Test_GetLaplacian (0.00s)
=== RUN   Test_GetSmallEigenVectors
--- PASS: Test_GetSmallEigenVectors (0.00s)
=== RUN   Test_KMeans
--- PASS: Test_KMeans (0.00s)
PASS
ok      getswgonum      0.006s
```

# Test coverage
The go tool is able to give us the coverage of our tests (i.e.) the percentage of code which is effectively tested  : 
``` bash
$ go test -coverprofile cover.out
PASS
coverage: 97.2% of statements
ok      getswgonum      0.005s
```
We cover 97% of our code. We can see by using `go tool cover` that the missing statements are in the `LoadAdjacendy` function : 
```bash
$ go tool cover -func cover.out
getswgonum/spectral.go:11:      LoadAdjacency           80.0%
getswgonum/spectral.go:20:      CreateSymmetricMatrix   100.0%
getswgonum/spectral.go:30:      GetDegrees              100.0%
getswgonum/spectral.go:41:      GetLaplacian            100.0%
getswgonum/spectral.go:53:      GetSmallestEigenVectors 100.0%
getswgonum/spectral.go:62:      KMeans                  100.0%
total:                          (statements)            97.2%
```
Missing statements are actually error cases. Let's fix that ! We add a test that tries to load a file that does not exist : 
```go
func Test_LoadAdjacencyError(t *testing.T) {
	_, err := LoadAdjacency("./unknown.txt")
	if e, ok := err.(*os.PathError); ok && e.Err == syscall.ENOSPC {
		t.Error("an error was expected")
	}
}
```
And now : 
```bash
$ go test -coverprofile cover.out
PASS
coverage: 100.0% of statements
ok      getswgonum      0.005s
```
That's it ! 100% of our code is now tested and ready for production.

# Benchmark the code
Go tool allows to easily write a benchmark to test and profile runtime performances. We add the following function to the file `spectral-test.go` : 
```go
func Benchmark_KMeans(b *testing.B) {
	A, _ := LoadAdjacency("./karate.csv")
	for n := 0; n < b.N; n++ {
		L := GetLaplacian(A)
		E := GetSmallestEigenVectors(L, 2)
		_, _ = KMeans(E, 2, 10)
	}
}
```
Let's run and profile the benchmark : 
```bash
$ go test -bench=. -cpuprofile cpu.out
goos: darwin
goarch: amd64
pkg: getswgonum
Benchmark_KMeans-12    	   10000	    189765 ns/op
PASS
ok  	getswgonum	2.066s
```
The algorithm was executed 10000 times in 2 seconds. Now we can analyze which calls take the most CPU time : 
```bash
$ go tool pprof cpu.out 
...
(pprof) top
Showing nodes accounting for 1810ms, 72.98% of 2480ms total
Dropped 49 nodes (cum <= 12.40ms)
Showing top 10 nodes out of 87
      flat  flat%   sum%        cum   cum%
     430ms 17.34% 17.34%      430ms 17.34%  gonum.org/v1/gonum/lapack/gonum.Implementation.Dlasr
     290ms 11.69% 29.03%      950ms 38.31%  gonum.org/v1/gonum/lapack/gonum.Implementation.Dlartg
     280ms 11.29% 40.32%      280ms 11.29%  math.Log
     180ms  7.26% 47.58%      370ms 14.92%  math.pow
     160ms  6.45% 54.03%     1620ms 65.32%  gonum.org/v1/gonum/lapack/gonum.Implementation.Dsteqr
     140ms  5.65% 59.68%      140ms  5.65%  runtime.kevent
     120ms  4.84% 64.52%      120ms  4.84%  gonum.org/v1/gonum/blas/gonum.Implementation.Dsymv
      80ms  3.23% 67.74%      120ms  4.84%  math.ldexp
      70ms  2.82% 70.56%       70ms  2.82%  gonum.org/v1/gonum/internal/asm/f64.GemvN
      60ms  2.42% 72.98%       60ms  2.42%  gonum.org/v1/gonum/internal/asm/f64.GemvT
```
We see that most of the time is used to compute the eigen vectors decomposition (Gonum uses the lapack library under the hood). This tool is very useful to optimize our programs, you can also use the `web` command in the `pprof` prompt to display a graphical tree of CPU usage : it's amazing.

# The main program
Finally we want to be able to execute our program. We will add a `main` function in the file `main.go` that split the members in two communities and display the result : 
```go
func main() {
	const nbCommunities = 2
	A, _ := LoadAdjacency("./karate.csv")
	L := GetLaplacian(A)
	E := GetSmallestEigenVectors(L, nbCommunities)
	labels, _ := KMeans(E, nbCommunities , 10)
	log.Print(labels)
}
```
It is not tested but you can see that this function is exactly the same as the first lines of our last test function `Test_KMeans`.

We build the executable and run our program : 
```bash
$ go build
$ ./getswgonum
2019/04/19 10:16:48 [0 0 1 0 0 0 0 0 1 1 0 0 0 1 1 1 0 0 1 1 1 0 1 1 1 1 1 1 1 1 1 1 1 1]
```
This result is pretty good, you can verify that by referring to the literature (links above).

# Conclusion
I hope you enjoyed our approach to build a simple machine learning program in Go language. The key points are : 
1. we have used the Gonum library which constitute an amazing work that provides a lot of powerful mathematical tools
2. we have used Test Driven Development to build a well tested program using intensively the `go test` command
3. we were able to analyze the runtime performance of our program thanks to the `go tool pprof` command

Try it yourself !