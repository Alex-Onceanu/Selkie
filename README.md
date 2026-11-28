# **Really fast sphere-tracing with Vulkan RTX** 

## **I. Abstract** 

My project is a minimal “smooth constructive solid geometry”, an editor for procedural 3D modeling. It is based on signed distance field raymarching, taking advantage of post-2020 raytracing cores on modern GPUs by using Vulkan’s _raytracing pipeline_ in order to achieve real-time framerates. This enables rendering 3D primitives which can be easily deformed but also smoothly combine, giving a more organic look to procedural models such as water. 

<img width="799" height="434" alt="Screenshot 2026-11-28 at 17 09 59" src="https://github.com/user-attachments/assets/f8555779-ae75-42ef-9e37-6365f35ccd89" />

Figure 1: Rainbow water 

<img width="797" height="414" alt="Screenshot 2026-11-28 at 17 10 06" src="https://github.com/user-attachments/assets/8f3773d7-8db1-41f1-98a4-38dbd9bfbab7" />

Figure 2: Smooth blending of deformed primitives 

## **II. Motivation** 

For my IGR201 solar system project last October, I did the rendering entirely with raytracing in an OpenGL fragment shader. So when I learned the only constraint for the IGR202 final project was raytracing, I decided to explore something different than last time. I had heard about modern GPUs having dedicated raytracing cores, and I wanted to explore this path of real-time raytracing. Since OpenGL only supports rasterization, I decided to go with Vulkan because it’s open-source, industry standard and the modern successor of OpenGL. 

<img width="798" height="470" alt="Screenshot 2026-11-28 at 17 10 15" src="https://github.com/user-attachments/assets/fe350146-cbc4-445f-b1f0-37e3564db2e6" />

Figure 3: The solar system project 

So I didn’t start with zero knowledge : I already had the experience of IGR201 for writing a small raytracer, and last year I followed the official Vulkan tutorial (so I already knew how to write the 1000 necessary lines of code to render a triangle). My primary goal with this project was to get good at Vulkan. 

I chose to focus on signed distance fields simply because I love procedural modeling. The outstanding work of _Inigo Quilez_ is what inspired me to study graphics and to choose Télécom for the IGR/IGD path. I wanted to understand raymarching better, and to find a way to perform realtime raymarching by using a ray-tracing pipeline instead of a compute one (I found very few resources online, it seems no one is interested in fast raymarching ;-; ) 

My main focus with this project is the _rendering_ part, but I still implemented a basic SDF editor as the _geometry_ component, and adapted the SPH fluid simulation TP to 3D for the _simulation_ part. I will now retrace the timeline of the past two months, including the many bugs I encountered and how I solved most of them. 


## **III. Timeline** 

### **III.1. Chapter 1 : Boilerplate hell** 

My starting point is a triangle. The problem is that this triangle is rendered using rasterization : the first step of the project is to setup a raytracing pipeline instead. Easier said then done, since Vulkan gives full control on what the GPU is supposed to do, every step of the setup is not only verbose but also very prone to bugs. From the 1000 initial lines of code, I kept around 700 and wrote 800 more to setup correctly the different objects involved in this pipeline (some of which had to be synchronized, since the GPU is working in parallel on multiple frames (of the _swapchain_ )). 

<img width="399" height="236" alt="Screenshot 2026-11-28 at 17 10 21" src="https://github.com/user-attachments/assets/1ba5d2ac-033d-40ee-9c20-e9366e76dc76" />


Figure 4: demonic output 

And if there is a mismatch in the size of some GPU buffer or a wrong parameter to the constructor of the acceleration structure, or the object that stores GPU to GPU memory mappings ( _descriptor sets_ ), the program doesn’t simply crash : the graphics driver does, and either the gpu reads from an illegal but unprotected memory slot (which causes demonic outputs), or the GPU simply freezes which causes the computer to crash. 

I think here is a good place to briefly summarize how the Vulkan raytracing pipeline works. 

<img width="905" height="472" alt="Screenshot 2026-11-28 at 17 10 27" src="https://github.com/user-attachments/assets/cf232ab7-bcb5-42dd-9bfc-d76cb4ba3abf" />

For my use-case, the objects will be stored as AABBs inside of an _acceleration structure_ (basically a BVH) in GPU memory. One of the advantages of using this raytracing pipeline is that the acceleration structure is optimized on a hardware level and handled by the drivers. Furthermore, its traversal is highly optimized : the ray-AABB intersection function is built within the raytracing cores directly with hardware, and similar rays are grouped together at runtime in order to minimize divergence between threads. 

One downside to letting the driver do the heavy lifting is that we must be really careful when calling any Vulkan function. I spent three days debugging because the struct I was giving to the GPU had the wrong memory alignment, so swapping the order of two variables fixed the issue. 

<img width="801" height="438" alt="Screenshot 2026-11-28 at 17 10 33" src="https://github.com/user-attachments/assets/d9eceb69-b4e4-4c89-bc27-e15c88c195b0" />

Figure 6: bliss. 

Now we don’t have vertex shaders and fragment shaders anymore, we instead use five new shader types. The first one is the ray generation shader, which computes the final color of the image (so it’s the one launching the primary rays, computing ray origin/direction etc). Then for each AABB intersected by the ray, the ray intersection shader is called which must determine if the ray intersects the procedural geometry inside the AABB. If there is an intersection, the any-hit shader is called for each intersection and must decide if the hit is accepted or not (which enables us to compute transparent objects or some tricks I’ll write about soon). The closest accepted hit triggers the closest-hit shader, which can compute the color and lighting of the object. Note that some of these stages can also recursively launch new rays (which gets us back to the ray generation…). Anyway on the January 14th I had my first ray-traced sphere ! 


### **III.2. Chapter 2 : Raymarching and existential crisis** 

#### **III.2.a. What is raymarching ?** 

Unlike raytracing, we do not find the explicit intersection between a shape and the ray. Instead, we _march_ along the ray, knowing at each step if we’re inside the shape or not yet, and after 10 to 100 iterations we usually find the intersection point. The shapes are represented as a function “signed distance field” or _SDF_ returning the minimal distance from a given point to the shape. So at each iteration we know what is the safe distance we can travel without touching anything, and take a step of this size along the ray direction. 

<img width="503" height="205" alt="Screenshot 2026-11-28 at 17 10 40" src="https://github.com/user-attachments/assets/48dc213d-dfe3-443d-9435-564c5f9ba478" />

Figure 7: the circles represent the safe distance at each iteration 

#### **III.2.b. Three approaches** 

As the name suggests, the raytracing pipeline is made for raytracing (it’s unfortunately not called the raymarching pipeline). To implement this algorithm with the 5 shader types we have at our disposal, we can imagine multiple approaches (since there is almost nothing about this on the internet). Here is the first idea I implemented. 

- The intersection shader always reports an intersection. The any-hit shader adds the ID of the current object to the “ray payload” (buffer that travels with the ray) and refuses the intersection, in order for the ray to “see” every object in its path. Then, the ray miss shader performs the raymarching based on the info in the ray payload. 

This has the advantage that in a large scene, a ray would have to know only about the objects it found on its path, so it’s a form of culling (why even consider the distance to the objects that are really far away ?). It worked well, but when there are many objects in the scene (which will eventually be the case once SPH will be implemented), the raymiss has still to consider 30+ objects for raymarching, which drops performance quite a lot. One solution might be to limit the number of objects in the ray payload, and only keep the closest to the camera. Unfortunately, this created holes.

<img width="543" height="323" alt="Screenshot 2026-11-28 at 17 10 46" src="https://github.com/user-attachments/assets/16a9596b-3546-4673-a286-f897ca917ee3" />

So I had to give up this idea, and start rewriting the setup for the next one. Here is the second approach. 

- Raymarch in ray intersection, but to know on what objects to iterate we have to give the GPU a big buffer ( _SSBO_ , Shader Storage Buffer Object), containing the information about each object and (more important) its neighbours. This allows us to use closest hit and ray miss for their intended purposes, which is computing colors. 

I initially thought this would be worse than the first approach in terms of performance, because one ray might have to perform raymarching multiple times instead of only once. It turns out culling is a thing, so usually only the raymarching of the closest object will be computed. But this approach has of course its limits. 

If we don’t limit the number of neighbours an object may have, we end up having the same bad performances as the first approach when not limiting anything. So we have to pick a subset of the neighbours (the ones closest to the camera usually). This causes some minor visual artefacts though. And also now there is the problem of finding the neighbours ! We would have to iterate on the objects CPU-side, which can be really slow. 

The good approach would be to implement the Sweep and Prune algorithm here, but I ended up keeping the 𝑂(𝑛<sup>2</sup> ) naive one, because the objects that are numerous are the water particles, and for them we already have the neighbours with the grid system, used for physics computation. 

I also thought of a third approach which could be even faster : 

- when multiple objects merge together, compute every couple of objects in the merge, and create a separate object for it. Now we only have two types of objects : solo and couple. This enables us to raymarch in less than 4 iterations (we can technically even solve the ray-couple intersection analytically for spheres using a degree 4 polynomial !). 

This approach was indeed super fast. The problem is they caused the same artefacts as the second approach, but way worse. The continuity of the shape was broken when more than 2 objects merged together, creating Voronoi-like patterns. Unfortunately, it is unusable. This is where the existential crisis kicks in : the only fast solution I found to the initial “can we raymarch quickly ?” question causes ugly artefacts. So I ended up using the second approach, even though it’s not as fast as I think we could get, and also has minor Voronoi artefacts. 

A few days ago (so too late), I found a conference of the team that made the _Dreams_ game engine (which is probably the only successfull video game made entirely with ray marching), talking about having the exact same artefact I had, which they managed to solve using a clever algorithm. I’d love to find out if it was possible to solve the artefacts of my third approach, which would give a tremendous performance boost. 

#### **III.2.c. Rendering using raymarching** 

Using SDFs for rendering has a ton of advantages. We basically get soft shadows for free (by looking at the minimal distance the marching found on its way and mapping this directly to shading), normals (just compute the derivative with central differences), ambient occlusion (I didn’t implement it, but just by calling the _SDF_ on a point a bit above the surface (according to the normal), we have a good approximation of AO). And using the raytracing pipeline has the advantage of giving us reflections for free with a simple recursive call. 

#### **III.2.d. A quick word on blending** 

How do we combine multiple objects in a blobby way ? First of all, raymarching a scene with 2 objects is the same as having a single _SDF_ which is the min of the two objects’ SDFs. But now, if we replace that min by a “smooth min”, we get the nice blobby look. By deriving it, we get the “blend coef” : the color of the smooth union of two objects must go smoothly from one to the other. 

<img width="633" height="329" alt="Screenshot 2026-11-28 at 17 10 52" src="https://github.com/user-attachments/assets/4a062528-f7d1-4727-b792-32ad57b744ea" />

Figure 9: blend between mirror and checkerboard 

The problem is when blending between more than two objects. How do we get this coefficient if the smooth min is 2-ary ? For the distance we just “fold” the function. So we get this weird artefact : 

<img width="477" height="362" alt="Screenshot 2026-11-28 at 17 10 56" src="https://github.com/user-attachments/assets/95ca48ac-1969-4855-91d2-39eff608619f" />

Figure 10: black was chosen for visualization, but I had this same discontinuity. 

This is caused by the non-associativity of the smooth minimum. After investigation, I found out there is a single assocaitive N-ary smooth min : the exponential one. 

<img width="396" height="94" alt="Screenshot 2026-11-28 at 17 11 02" src="https://github.com/user-attachments/assets/22d3109c-507f-4bbc-903f-c9eda4c0372b" />


This fixed the issue, but caused some other problems because the exponential went to 0 too quickly, which made my objects disappear in the abyss of NaN. Had to normalize it in some way. Also with some clever tricks and a few negative signs, we can compute the _smooth substraction_ , which enables us to make smooth holes in object by making some primitives “negative”. 


### **III.3. Chapter 3 : geometry and simulation** 

#### **III.3.a. Geometry** 

The hardest part in implementing deformations for objects was the Vulkan objects’ rebuild. We would have to update the acceleration structure and SSBOs whenever an object would change. Also when deforming or rotating an object, its bounding box has to adapt to the change. 


<img width="558" height="336" alt="Screenshot 2026-11-28 at 17 11 07" src="https://github.com/user-attachments/assets/238c8e4e-deb2-4455-b38a-728c0e5db71f" />

Figure 11: Arvo’s algorithm computes the bounding AABB of a rotated object. 

But I implemented around ten different deformations (I got the math from Inigo Quilez’s website), which you can see in the video. 

I didn’t make an UI, all of the modifications to objects are made when pressing some button and moving the mouse. 

#### **III.3.b. Simulation** 

For this, I simply adapted the SPH TP to 3D, and instead of rendering circles I add smooth spheres to my scene. I tried multithreading the CPU part, but it didn’t really speed up the program. Also I couldn’t manage to compile with -O3 because my GPU would crash when launching the program, and I have no clue how to solve this bug. So the CPU physics part is the main bottleneck which limits us to around 200 particles if we want 60FPS (the CPU is so slow in debug mode…). 

For rendering refraction, I first launch a “refracted” ray which inverts the value of all SDFs (because it travels _inside_ the water), then an “out” ray which completely ignores water. 



<img width="479" height="297" alt="Screenshot 2026-11-28 at 17 11 14" src="https://github.com/user-attachments/assets/051b76b1-0118-4a1d-87ef-e6b6bf25d69e" />

Figure 12: pink means total reflection

## **IV. Conclusion** 

I truly learned a lot from this project and improved by a lot in Vulkan. So I think my goal for it is met. I am still a bit disappointed about the performances, so I will keep thinking about new approaches and working on the engine (which I would like to call the _Selkie_ engine), in order to find ways to use the ray tracing cores to finally have performant ray marching. 

On a more philosophical note, I truly think ray marching could bring to the video games industry the interactivity it’s currently missing. Too many games focus entirely on photorealism instead of focusing on interacting with the objects around the player. Real-time deformations of litterally any object could create some awesome experiences, at least I think. 

## **V. Sources** 

https://iquilezles.org/articles/ 

https://docs.vulkan.org/guide/latest/extensions/ray_tracing.html 

https://docs.indreams.me/en/game-info/what-is-dreams 

https://store.steampowered.com/app/661920/Claybook/ 



9 

