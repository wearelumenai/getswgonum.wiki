Most data scientists works with Python. Well known machine learning libraries allows them to solve many real world problems. Our company is no exception.

As  a computer scientist, I work with many languages, one of them is Go ([https://tour.golang.org/](https://tour.golang.org/)). This language has good qualities : it is easy to write or read (not as easy as Python but much easier than C or C++ for instance), and it compiles to native libraries with high performance.

This article is an introduction to go programming for data scientists. We will use some mathematical libraries, one of them is Gonum ([https://github.com/gonum/gonum](https://github.com/gonum/gonum)). This excellent library provides linear algebra, statistics and a lot more. In Go, the central repository of all libraries is Github.

# Zachary karate club
This is a well known dataset that describes a graph which nodes are members and edges indicates that members are friends. We will try to find communities of members using spectral clustering. I like this example because we will see how to manipulate matrices in Go as well as a Kmeans implementation.
see [http://konect.cc/networks/ucidata-zachary/](http://konect.cc/networks/ucidata-zachary/) and [https://en.wikipedia.org/wiki/Zachary's_karate_club](https://en.wikipedia.org/wiki/Zachary%27s_karate_club) for more information.

# Test Driven Development
We are really attached to produce good quality software. One way to achieve this is to do TDD : Test Driven Development. It's a very simple concept : each feature of a program is written in short cycle composed of 3 steps :
1. Write a test
1. Write production code that fulfill the test
1. Refactor the code

Using TDD allows to produce fully tested software. We will use this method to build our program. If you don't already use it, I hope I will convince you to give it a try for your own development.

More information on TDD here : [http://butunclebob.com/ArticleS.UncleBob.TheThreeRulesOfTdd](http://butunclebob.com/ArticleS.UncleBob.TheThreeRulesOfTdd)

# Load the dataset in a matrix
The dataset is given in the `karate.csv` file. We want to load it in a matrix type. Let us begin by writing our first test, in the file `spectral_test.go` 

```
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
We first load the data in a matrix and then we test if it is correct : 
1. there must be 34 members
2. member 0 is a friend of member 11
3. member 0 is not a friend of member 29

Of course, this test will fail because we have not provided an implementation for the function `LoadAdjacency`.

We will write the production code in the file `spectral.go` (2nd step of TDD cycle) :

```
func LoadAdjacency(path string) (mat.Symmetric, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	edges, err := csv.NewReader(file).ReadAll()
	A := mat.NewSymDense(34, nil)
	for _, edge := range edges {
		start, _ := strconv.Atoi(edge[0])
		end, _ := strconv.Atoi(edge[1])
		if start > 34 || end > 34 {
			panic("")
		}
		A.SetSym(start-1, end-1, 1.)
	}
	return A, err
}
```

In this code, we uses the Gonum library to build a matrix of type Symmetric. Now we run the test and see that it passes : 
```
$ go test . -v
=== RUN   Test_LoadAdjacency
--- PASS: Test_LoadAdjacency (0.00s)
PASS
ok      getswgonum      0.005s
```

We would want our program to be more readable. Let us split the `LoadAdjacency` in two separate function. This is called refactoring, the third and last step of the TDD cycle : 
```
func LoadAdjacency(path string) (mat.Symmetric, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	edges, err := csv.NewReader(file).ReadAll()
	A := CreateSymmetricMatrix(edges)
	return A, err
}

func CreateSymmetricMatrix(edges [][]string) mat.Symmetric {
	A := mat.NewSymDense(34, nil)
	for _, edge := range edges {
		start, _ := strconv.Atoi(edge[0])
		end, _ := strconv.Atoi(edge[1])
		if start > 34 || end > 34 {
			panic("")
		}
		A.SetSym(start-1, end-1, 1.)
	}
	return A
}
```
We have finished our first TDD cycle !

# Compute the Laplacian Matrix
The Laplacian is given by **L = D - A** where **A** is the adjacency matrix and **D** is a diagonal matrix which values are the node degrees. We will proceed in two TDD cycle :
1. Compute the **D** matrix
1. Compute the **L** matrix

## The **D** matrix
First we write a test in `spectral_test.go` : 
```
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
```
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
```
$ go test . -v
=== RUN   Test_LoadAdjacency
--- PASS: Test_LoadAdjacency (0.00s)
=== RUN   Test_GetDegrees
--- PASS: Test_GetDegrees (0.00s)
PASS
ok      getswgonum      0.005s
```

# The **L** matrix
First write a test : 
```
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
The production code : 
```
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
```
$ go test . -v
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
We want to run a clustering algorithm ; for this we need a vector space. Thus we will not work on the laplacian matrix but on its eigen vectors. We need the eigen vectors corresponding to the smallest eigen values.

Let's write the test : 
```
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
}
```
In this test we check that the result has 34 rows (the number of members) and 4 columns (the number of dimension we want for clustering).

Now we write the implementation :
```
func GetSmallestEigenVectors(L mat.Symmetric, k int) mat.Matrix {
	n := L.Symmetric()
	decomposition := mat.EigenSym{}
	decomposition.Factorize(L, true)
	E := mat.NewDense(n, n, nil)
	decomposition.VectorsTo(E)
	return E.Slice(0, n, n-k, n)
}
```
This is really easy thanks to Gonum !

Tests pass : 
```
$ go test . -v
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
# Now the Kmeans
Now we will write our last test :
```
func Test_KMeans(t *testing.T) {
	A, _ := LoadAdjacency("./karate.csv")
	L := GetLaplacian(A)
	E := GetSmallestEigenVectors(L, 4)
	labels, _ := KMeans(E, 2, 10)
	
	l00 := labels[0]
	l33 := labels[33]

	if l00 == l33 {
		t.Error("1 and 34 should not be in the same community")
	}
	if labels[2] != l00 {
		t.Error("1 and 2 should not be in the same community")
	}
	if labels[32] != l33 {
		t.Error("33 and 34 should not be in the same community")
	}
}
```
We have introduce the las function to be implemented : `KMeans` and we test the following fact (that are well known - see the documentation linked above) :
1. member 0 and member 33 are not in the same community
1. member 2 is in the same community as member 1
1. member 32 is in the same community as member 33

