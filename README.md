# Project is Finished
My work on this project has stalled, and in that time, better alternatives have emerged, such as Horukomesu's AutoModeler, which may be more effective, stable, and feature complete than this experiment. As such, and since I am planning no future work on this project, it has been archived.

# Pointgram
![image](https://github.com/user-attachments/assets/ed69d35c-7b11-4687-ab25-f1e821603566)

Pointgram is a tool that allows the user to perform manual feature extraction across multiple input images, store the features as a project file, and call COLMAP (through PyCOLMAP) to use those features to solve the input images' camera's intrinsic and extrinsic properties, as well as the locations of the points. This is a common technique in vehicle modeling and other artistic reverse engineering applications where photogrammetry through automatic feature extraction may not be possible, such as with a reference set of objects that are the same shape, but different colors, or with different backgrounds.

A historical example of this functionality is the program Autodesk ImageModeler 2009, which is still commonly used, especially in the hobbyist or amatuer vehicle modeling scene. Some features of ImageModeler are out of scope for this project, such as the in-program modeling tools, but its feature set is a general target for this program's functionality.

Currently, the program is capable of all steps from image export to reconstructed scene export in GLTF format, but some key features are missing:

- Camera distortion model support
- Camera intrinsic locking, camera grouping
- Point-to-point distance definition for rescaling
- Three-point plane picking for coordinate system definition
- Planar point cloud detection and degeneracy warning

The program has been tested with Python 3.14 and PyCOLMAP 4.1.1 (COLMAP 4.1.1). It uses PySide6 v6.11.1 for UI operations, along with the Tango icons included in the repository.
