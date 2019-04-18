Most data scientists works with Python. Well known machine learning libraries allows them to solve many real world problems. Our company is no exception.

As  a computer scientist, I work with many languages, one of them is Go ([https://tour.golang.org/](https://tour.golang.org/)). This language has good qualities : it is easy to write or read (not as easy as Python but much easier than C or C++ for instance), and it compiles to native libraries with high performance.

This article is an introduction to go programming for data scientists. We will use some mathematical libraries, one of them is Gonum ([https://github.com/gonum/gonum](https://github.com/gonum/gonum)). This excellent library provides linear algebra, statistics and a lot more. In Go, the central repository of all libraries is Github.

# Zachary karate club
This is a well known dataset that describes a graph which nodes are members and edges indicates that members are friends. We will try to find communities of members using spectral clustering. I like this example because we will see how to manipulate matrices in Go as well as a Kmeans implementation.
see [http://konect.cc/networks/ucidata-zachary/](http://konect.cc/networks/ucidata-zachary/) and [https://en.wikipedia.org/wiki/Zachary's_karate_club](https://en.wikipedia.org/wiki/Zachary%27s_karate_club) for more information.

# Test Driven Development
We are really attached to produce good quality software. One way to achieve this is to do TDD : Test Driven Development. It's a very simple concept : each feature of a program is written in short cycle composed of 3 steps :
1. Write a test
2. Write production code that fulfill the test
3. Refactor the code

Using TDD allows to produce fully tested software. We will use this method to build our program.

